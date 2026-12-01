"""The wrapper-side retry of the image M-RoPE table guard (MROPE_SWITCH_GUARD).

The engine (src/models/qwen4exp/serve/qfn_image.cpp) refuses to switch the global image M-RoPE table while another
batch slot decodes, says the ERR, and is idle: no DONE follows. generate_batched dispatches such a refused request
again (bounded, spaced), and only that one: any other EngineError ends the request as it always did.

Two drives: a stubbed ProcessEngine for the exact dispatch/hold bookkeeping, and the real Service over HTTP behind
a fake engine script that refuses the first dispatch and serves the second."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine.process import MROPE_SWITCH_GUARD, EngineError, ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

OTHER_ERR = "cannot decode: the CUDA device fell over"

# The fake engine: PROMPT/PROMPTI held by handle, PMATCH always "0:0 0:0", a GEN answers T lines and DONE.
# A prompt whose bytes carry MROPEGUARD gets the guard's ERR -- the first `--guard` of them, then it is served
# (a refusal leaves the engine idle, as the real one is). OTHERERR gets a different EngineError's ERR, always.
FAKE_GUARD = r'''import queue, sys, threading
_out_lock = threading.Lock()
def print(*a, end="\n", sep=" ", flush=False, file=None):
    with _out_lock:
        sys.stdout.write(sep.join(str(x) for x in a) + end)
        if flush:
            sys.stdout.flush()
args = sys.argv[1:]
log = open(args[args.index("--log") + 1], "a") if "--log" in args else None
guard = int(args[args.index("--guard") + 1]) if "--guard" in args else 0
lines = queue.Queue()
def reader():
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
        l = raw.decode().strip()
        if l.startswith("PROMPT ") and not l.startswith("PROMPTI"):
            body = rd.read(int(l.split()[1])).decode()
            hold(body.encode("utf-8"))
            continue
        lines.put(l)
    lines.put(None)
def hold(ids):
    global hseq
    hseq += 1
    prompts[hseq] = list(ids)
    print(f"PROMPT {hseq} {len(ids)}", flush=True)
prompts, hseq = {}, 0
threading.Thread(target=reader, daemon=True).start()
print("INFO engine=fake text_prompt=1 batch_slots=2", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = lines.get()
    if line is None or line in ("QUIT", "STOP", "BYIELD", "STATS") or line.startswith(("BSTOP ", "PFREE ", "STOP ")):
        if line == "QUIT":
            break
        if line.startswith("PFREE "):
            prompts.pop(int(line.split()[1]), None)
        continue
    f = line.split()
    if line.startswith("PMATCH "):
        print(f"PMATCH {f[1]} 0:0 0:0", flush=True)
        continue
    if line.startswith(("GEN ", "SGEN ", "BGEN ")):
        slot = int(f[1]) if f[0] in ("BGEN", "SGEN") else None
        max_new = int(f[2] if slot is not None else f[1])
        hh = f[-1][1:].partition("+")[0]
        ids = prompts[int(hh)]
        if log:
            log.write(f"{f[0]} {slot} {len(ids)}\n")
            log.flush()
        txt = bytes(ids)
        if guard > 0 and b"MROPEGUARD" in txt:
            guard -= 1
            print("ERR cannot switch image M-RoPE table while another batch slot is actively decoding", flush=True)
            continue
        if b"OTHERERR" in txt:
            print("ERR cannot decode: the CUDA device fell over", flush=True)
            continue
        toks = list(b"ok, done.") + [257]
        n = max_new if slot is None else 1
        for t in toks[:n]:
            print(f"T {t}", flush=True)
        print(f"DONE {min(n, len(toks))} {len(ids)} 5.0 1.0 stop 0 0 0", flush=True)
        if slot is not None:
            print(f"BADM {slot} 0", flush=True)
        continue
sys.stdout.flush()
'''


def stub_engine():
    """A ProcessEngine whose engine-side methods are Python stubs (the style of test_parallel's direct drives)."""
    import queue as q
    from serve.engine.process import AdmissionQueue
    e = ProcessEngine("missing-executable", [], lazy=True)
    e.gen = 1
    e.batch = 2
    e.info = {}
    e.max_context = 4096
    e.alive = lambda: True
    e.slot_cv = threading.Condition()
    e.ctl = threading.Lock()
    e.admission = AdmissionQueue()
    e.slot_busy = [False, False]
    e.slot_held = [0, 0]
    e.slot_epoch = [0, 0]
    e.slot_used = [0.0, 0.0]
    e.slot_order = [0, 1]
    e.slot_owner = {}
    e.slot_thread = [None, None]
    e.slot_q = [q.Queue(), q.Queue()]
    e.waiting = 0
    e.wait_lens = []
    e.ctl_epoch = 0
    e.slot_ends = 0
    e.last = None
    e._yielded = None
    e._ctl_erred = False
    e.MROPE_RETRY_S = 0.01       # the waits are proven by the counts, not paid for in the suite
    e.sent = []
    e._send = e.sent.append
    e.holds = [0]
    e._hold_prompt = lambda ids, emb: (e.holds.__setitem__(0, e.holds[0] + 1) or (e.holds[0], len(ids)))
    e._meet = lambda handle, born: [0, 0]
    e.eos_ids = lambda: set()

    def take_control(cancel, plen, after_epoch=None):
        e.ctl.acquire()
        if False:
            yield None
        return True

    e._take_control = take_control
    return e


def refusing_control(e, errors, tokens=()):
    """The _control stub: dispatch number n raises errors[n] (setting _ctl_erred, as the engine's ERR line does),
    else streams `tokens` through on_token and ends the run."""
    calls = [0]

    def control(cancel, on_token, **kw):
        calls[0] += 1
        if calls[0] <= len(errors):
            e._ctl_erred = True
            raise errors[calls[0] - 1]
        for t in tokens:
            on_token(t)
        e._ctl_result = ("done", None)
        if False:
            yield None
    e._control = control
    return calls


class GuardRetryAtTheEngine(unittest.TestCase):
    def test_a_guard_refusal_is_dispatched_again_and_the_client_is_served(self):
        e = stub_engine()
        refusing_control(e, [EngineError(MROPE_SWITCH_GUARD)], tokens=(65, 66))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            got = [t for t in e.generate_batched([10, 11, 12], 2, {}, threading.Event()) if t is not None]
        self.assertEqual(got, [65, 66])
        self.assertEqual([s for s in e.sent if s.startswith("GEN ")], ["GEN 2 #1", "GEN 2 #2"], e.sent)
        self.assertEqual(e.holds[0], 2, e.sent)                       # held again for the second dispatch...
        self.assertEqual([s for s in e.sent if s.startswith("PFREE ")], ["PFREE 1", "PFREE 2"], e.sent)
        # ... never held twice at once, and every hold freed
        warn = [x for x in out.getvalue().splitlines() if "[server] warning:" in x]
        self.assertEqual(len(warn), 1, out.getvalue())
        self.assertIn(MROPE_SWITCH_GUARD, warn[0])
        self.assertIn("try 1 of 5", warn[0])

    def test_another_engine_error_is_not_dispatched_again(self):
        e = stub_engine()
        calls = refusing_control(e, [EngineError(OTHER_ERR)])
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(EngineError) as ctx:
            list(e.generate_batched([10, 11, 12], 2, {}, threading.Event()))
        self.assertEqual(str(ctx.exception), OTHER_ERR)
        self.assertEqual(calls[0], 1)
        self.assertEqual([s for s in e.sent if s.startswith("GEN ")], ["GEN 2 #1"], e.sent)
        self.assertNotIn("warning", out.getvalue())
        self.assertEqual([s for s in e.sent if s.startswith("PFREE ")], ["PFREE 1"], e.sent)

    def test_a_refusal_that_already_streamed_tokens_is_not_dispatched_again(self):
        e = stub_engine()
        dispatches = {"n": 0}

        def control(cancel, on_token, **kw):
            dispatches["n"] += 1
            on_token(65)
            yield False                          # the wrapper's run loop hands 65 on before the next line is read
            e._ctl_erred = True
            raise EngineError(MROPE_SWITCH_GUARD)
        e._control = control
        got = []
        with self.assertRaises(EngineError):
            for t in e.generate_batched([10, 11, 12], 2, {}, threading.Event()):
                got.append(t)
        self.assertEqual([t for t in got if t is not None], [65])   # the client keeps what streamed...
        self.assertEqual(dispatches["n"], 1)                        # ... and nothing is generated twice
        self.assertEqual([s for s in e.sent if s.startswith("GEN ")], ["GEN 2 #1"], e.sent)

    def test_a_cancelled_client_does_not_spin_through_the_retries(self):
        e = stub_engine()
        refusing_control(e, [EngineError(MROPE_SWITCH_GUARD)] * 10)
        cancel = threading.Event()
        cancel.set()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(EngineError) as ctx:
            list(e.generate_batched([10, 11, 12], 2, {}, cancel))
        self.assertEqual(str(ctx.exception), MROPE_SWITCH_GUARD)     # the original error path, unchanged
        self.assertEqual([s for s in e.sent if s.startswith("GEN ")], ["GEN 2 #1"], e.sent)
        self.assertNotIn("warning", out.getvalue())

    def test_the_retries_are_bounded(self):
        self.assertEqual(ProcessEngine.MROPE_RETRY_MAX, 5)
        self.assertGreater(ProcessEngine.MROPE_RETRY_S, 0.0)
        self.assertLessEqual(ProcessEngine.MROPE_RETRY_S, 0.4)
        e = stub_engine()
        e.MROPE_RETRY_MAX = 2
        refusing_control(e, [EngineError(MROPE_SWITCH_GUARD)] * 10)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(EngineError) as ctx:
            list(e.generate_batched([10, 11, 12], 2, {}, threading.Event()))
        self.assertEqual(str(ctx.exception), MROPE_SWITCH_GUARD)     # gives up on the original error
        self.assertEqual(len([s for s in e.sent if s.startswith("GEN ")]), 3, e.sent)   # 1 + 2 retries
        self.assertEqual(len([x for x in out.getvalue().splitlines() if "[server] warning:" in x]), 2)

    def test_the_guard_string_is_the_engine_s_verbatim(self):
        cpp = Path(__file__).resolve().parents[2] / "src" / "models" / "qwen4exp" / "serve" / "qfn_image.cpp"
        self.assertIn(f'"ERR {MROPE_SWITCH_GUARD}\\n"', cpp.read_text(encoding="utf-8"))


class GuardRetryOverHttp(unittest.TestCase):
    """The real Service and ProcessEngine over HTTP, the fake engine refusing the first dispatch."""

    def start(self, guard):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_engine.py"
        script.write_text(FAKE_GUARD, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = subprocess.Popen
        extra = ["--batch", "2", "--guard", str(guard), "--log", str(self.log)]
        with mock.patch.object(subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = ProcessEngine("basalt", extra)
        tok = ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def chat(self, text, max_tokens=64):
        body = {"model": "basalt", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def dispatches(self):
        return [x for x in self.log.read_text().splitlines() if x.startswith("GEN ")]

    def test_the_guard_refusals_first_dispatch_and_the_second_is_served(self):
        self.start(1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            reply = self.chat("look at this MROPEGUARD please")
        self.assertEqual(reply["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(len(self.dispatches()), 2, self.dispatches())   # refused, dispatched again, served
        warn = [x for x in out.getvalue().splitlines() if "[server] warning:" in x]
        self.assertEqual(len(warn), 1, out.getvalue())
        self.assertIn(MROPE_SWITCH_GUARD, warn[0])

    def test_another_engine_error_reaches_the_client_as_the_error_it_was(self):
        self.start(0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(urllib.error.HTTPError) as ctx:
            self.chat("boom OTHERERR")
        self.assertEqual(ctx.exception.code, 500)
        self.assertEqual(len(self.dispatches()), 1, self.dispatches())   # not retried
        self.assertNotIn("dispatching it again", out.getvalue())


if __name__ == "__main__":
    unittest.main()
