#!/usr/bin/env bash
# ============================================================================
# TP-6 wire-knob numerics + acceptance harness — bf16 vs fp32 arms (ABBA).
# Board: Tensor Parallelism · task t_a986ef97 (staged under root t_080653bf).
# Repo: azido-azide-azide/basalt · branch tp-re-1210 · file tools/tp6_wire_abba.sh
#
# WHAT THIS DRIVES (per wire arm, on the 27B production line):
#   acceptance : ABBA-ordered conv/struct/prose spec-8 bench; draft acceptance %
#                POOLED per fixture per wire (sum accepted / sum drafted — NEVER
#                mean-of-percentages, the spec-decode rule).
#   numerics   : PPL/KLD (tools/ppl_gate.py, per arm + --diff), greedy stability
#                (5 prompts, hash the ^output lines), needles (filled context).
#                Per the arch doc §2 numerics policy: cross-WIRE divergence at
#                reduction-order scale is EXPECTED — report where arms diverge,
#                never call it a failure by itself; never cross-mode byte equality.
#
# KNOB UNDER TEST: BASALT_TP_WIRE=bf16|fp32 (default bf16 = today's bits).
#   Arms   A = BASALT_TP_WIRE unset (bf16)   B = BASALT_TP_WIRE=fp32
#   Order  A B B A  (ABBA — cancels clock/drift state across cold engine starts)
#   The order is a CONSTANT in this script (ABBA_ORDER) and is self-verified at
#   startup (verify_abba). It is enforced by the harness, not by hand: there is
#   no flag or env that reorders it, and the per-arm wire-state gate (wire_gate)
#   VOIDs any arm whose engine log contradicts its intended wire.
#
# HARD GUARDS (this script NEVER touches the live engine):
#   1. require_window_grant — refuses to RUN unless a window grant file names this
#      task and a window, and is fresh. (--plan / --guard-selftest need no grant.)
#   2. require_window_live  — read-only probe: refuses if the production serve
#      answers (a live brain means the window is not actually open). This harness
#      never stops/starts production; the window wrapper owns that lifecycle.
#   3. guarded_exec         — backstop: refuses any command that could touch the
#      live engine (llm-flip, kill/pkill/restart/systemctl, v1/load|unload).
#   Reading logs, /metrics and /slots on the serve CT is permitted; this script
#   only reads those and spawns its OWN bench/engine children (which basalt-bench
#   and ppl_gate.py manage internally — this script issues no engine lifecycle).
#
# MODES:
#   --plan             print the fixture matrix + ABBA order + exact command
#                      sequence; touches NOTHING (safe on any machine).
#   --guard-selftest   exercise the guard branches locally; touches NOTHING.
#   (default, run)     require a window grant, then drive the ABBA arms.
#
# USAGE (inside a granted window, on the serve CT):
#   BASALT_TP1210_TREE=/root/basalt-tp1210 \
#   WINDOW_DIR=/root/tp6-<stamp> \
#   TP6_WINDOW_GRANT=/root/tp6-window.grant \
#   TP6_PPL_BASE=/path/to/base.kld \
#   TP6_TOKENIZER_DIR=/path/to/pack/tokenizer \
#     ./tp6_wire_abba.sh
#
# WINDOW GRANT FILE format (created by the window wrapper only when a window is
# granted for this task; see require_window_grant for the refusal text):
#   task: t_a986ef97        (or the root task t_080653bf)
#   window: tp6-wire-<stamp>
#   granted_by: <orchestrator / Leon>
#   notes: <free text>
# ============================================================================
set -uo pipefail

# ------------------------------------------------------------------ task id
TASK_ID="${TP6_TASK_ID:-t_a986ef97}"
ROOT_TASK_ID="t_080653bf"

# ------------------------------------------------- config (env-overridable)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Auto-detect the tree when this script lives in a BUILT tree's tools/ (committed form:
# <tree>/tools/tp6_wire_abba.sh). The check is the bench binary, not a bare ../bin — a copy
# staged at /root/ would otherwise match /bin and set TREE=/ (LXC/CT staging location).
if [ -z "${BASALT_TP1210_TREE:-}" ] && [ -x "$SCRIPT_DIR/../bin/basalt-bench" ]; then
  TREE="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  TREE="${BASALT_TP1210_TREE:-/root/basalt-tp1210}"
fi
TOOLS="$TREE/tools"
PACK27="${BASALT_QWEN35_PACK:-/mnt/llm-fast/basalt-pack/Qwen3.8-27B-QUASAR-NVFP4.basalt}"
BENCH="$TREE/bin/basalt-bench"
ENG="$TREE/bin/basalt"
PROMPTS_SRC="${TP5_PROMPTS:-/root/tp5/prompts}"
PPL_BASE="${TP6_PPL_BASE:-}"                 # KL-divergence base (wikitext-2); empty => PPL/KLD NOT-RUN
TP6_PPL_CHUNKS="${TP6_PPL_CHUNKS:-20}"
TP6_TOKENIZER_DIR="${TP6_TOKENIZER_DIR:-}"   # pack tokenizer/ dir for needle tokenization; empty => NEEDLES_NOT-RUN
SERVE_METRICS="${TP6_METRICS_URL:-http://127.0.0.1:8097/metrics}"
GRANT_FILE="${TP6_WINDOW_GRANT:-/root/tp6-window.grant}"
GRANT_MAX_AGE_S="${TP6_GRANT_MAX_AGE_S:-86400}"

# --------------------------------------------- the 27B production measurement line
ACCEPT_FIXTURES="conv,struct,prose"
ACCEPT_DEPTH=16384
ACCEPT_SPEC=8
ACCEPT_CTX=262144
GREEDY_CTX=32768
GREEDY_PROMPTS=5
GREEDY_SPEC=0                 # proven TP-safe (TP-5 probe256k shape); isolates the wire from drafter effects
NEEDLE_CTX=196608
NEEDLE_SPEC=0
NEEDLE_COUNT=3
NEEDLE_TOKENS=("BLUE-ORCHID-7741" "COPPER-FERRY-2216" "GRANITE-WISP-9083")

# ------------------------------------------------ ABBA arm table (ENFORCED)
ABBA_ORDER=(A B B A)
arm_wire() { case "$1" in A) echo "bf16";; B) echo "fp32";; *) echo "?";; esac; }
arm_knob() { case "$1" in A) echo "unset";; B) echo "fp32";; *) echo "?";; esac; }

verify_abba() {
  local expect="A B B A" got="${ABBA_ORDER[*]}"
  [ "$got" = "$expect" ] || { echo "ABBA_NOT_ENFORCED: order is '$got', expected '$expect'" >&2; exit 4; }
  [ "$(arm_wire A)" = "bf16" ] && [ "$(arm_wire B)" = "fp32" ] \
    || { echo "ABBA_NOT_ENFORCED: arm->wire mapping wrong" >&2; exit 4; }
  [ "$(arm_knob A)" = "unset" ] && [ "$(arm_knob B)" = "fp32" ] \
    || { echo "ABBA_NOT_ENFORCED: arm->knob mapping wrong" >&2; exit 4; }
}

# ------------------------------------------------------------------ modes
MODE="run"
case "${1:-}" in
  --plan)            MODE="plan"; shift ;;
  --guard-selftest)  MODE="guard-selftest"; shift ;;
  --help|-h)         MODE="help"; shift ;;
  "")                MODE="run" ;;
  *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
esac

# OUTPUT dir: required for a run; a placeholder for --plan (never created there).
if [ "$MODE" = "run" ]; then
  OUT="${WINDOW_DIR:?set WINDOW_DIR to a fresh window dir (mkdir first) for a run}"
else
  OUT="${WINDOW_DIR:-/root/tp6-wire-PLANONLY}"
fi
R="$OUT/results"

# ------------------------------------------------------------------ logging
# stdout once + append to $OUT/abba.log only when it exists. (No `tee || echo`:
# with a missing WINDOW_DIR, tee still passes stdout through AND the fallback
# fires, printing every line twice.)
_logline() {
  local m="[$(date -Is)] $*"
  printf '%s\n' "$m"
  if [ -d "$OUT" ]; then printf '%s\n' "$m" >> "$OUT/abba.log" 2>/dev/null || true; fi
  return 0
}
log()  { _logline "$@"; }
warn() { _logline "WARN: $@"; }
err()  { _logline "ERROR: $@"; }
die()  { err "$*"; exit 1; }

# ============================================================================
# GUARD 3 (backstop): never touch the live engine.
# ============================================================================
FORBIDDEN_BASENAMES="llm-flip.sh llm-flip pkill kill killall systemctl"
FORBIDDEN_ARG_RE='llm-flip|/v1/load|/v1/unload'

guard_refusal() {
  echo "GUARD_REFUSAL: $1" >&2
  echo "  The TP-6 harness never touches the live engine: no llm-flip, no" >&2
  echo "  kill/pkill/restart/systemctl, no v1/load|unload, no config edits under" >&2
  echo "  /root/basalt. The window wrapper owns the engine lifecycle." >&2
  exit 3
}

guarded_exec() { # $1=command, rest=args — refuses live-engine lifecycle commands
  local cmd="$1"; shift
  local base="${cmd##*/}" a f
  for f in $FORBIDDEN_BASENAMES; do
    [ "$base" = "$f" ] && guard_refusal "command '$cmd' is a live-engine lifecycle command"
  done
  for a in "$cmd" "$@"; do
    if printf '%s' "$a" | grep -qE "$FORBIDDEN_ARG_RE"; then
      guard_refusal "argument '$a' references a forbidden live-engine target"
    fi
  done
  "$cmd" "$@"
}

# ============================================================================
# GUARD 1: refuse to run unless a live window is granted for this task.
# ============================================================================
grant_help() {
  cat >&2 <<EOF
  To grant a window for this task, the window wrapper writes a grant file
  (default: $GRANT_FILE, override with TP6_WINDOW_GRANT) of the form:
      task: $TASK_ID        (or the root task $ROOT_TASK_ID)
      window: tp6-wire-<stamp>
      granted_by: <orchestrator / Leon>
      notes: <free text>
  The grant is only written once the wrapper has stopped production, armed the
  rescue chain, and confirmed the GPUs are free (arch doc §6.3 window protocol).
EOF
}

require_window_grant() {
  local gf="$GRANT_FILE" mtime now age
  if [ ! -f "$gf" ]; then
    err "WINDOW_GRANT_REFUSED: no grant file at '$gf'."
    err "  This harness refuses to run outside a granted GPU window for task $TASK_ID"
    err "  (the rig's GPUs are VRAM-exclusive with the production brain)."
    grant_help
    exit 1
  fi
  [ -s "$gf" ] || { err "WINDOW_GRANT_REFUSED: grant file '$gf' is empty."; grant_help; exit 1; }
  if ! grep -qE "^[[:space:]]*task:[[:space:]]*($TASK_ID|$ROOT_TASK_ID)([[:space:]]|$)" "$gf"; then
    err "WINDOW_GRANT_REFUSED: grant '$gf' does not name task $TASK_ID (or root $ROOT_TASK_ID)."
    grant_help; exit 1
  fi
  if ! grep -qE "^[[:space:]]*window:[[:space:]]*[^[:space:]]" "$gf"; then
    err "WINDOW_GRANT_REFUSED: grant '$gf' has no 'window:' line."; grant_help; exit 1
  fi
  mtime=$(stat -c %Y "$gf" 2>/dev/null || echo 0)
  now=$(date +%s)
  age=$((now - mtime))
  if [ "$age" -gt "$GRANT_MAX_AGE_S" ]; then
    err "WINDOW_GRANT_REFUSED: grant '$gf' is stale (${age}s old > ${GRANT_MAX_AGE_S}s max)."
    grant_help; exit 1
  fi
  log "WINDOW_GRANT_OK: $gf names task $TASK_ID + window, ${age}s old"
}

# ============================================================================
# GUARD 2: read-only probe — the production serve must be DOWN for a real window.
# ============================================================================
require_window_live() {
  local rc=0 code
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$SERVE_METRICS" 2>/dev/null) || rc=$?
  case $rc in
    0)
      err "WINDOW_LIVE_REFUSED: the production serve answers at $SERVE_METRICS (HTTP $code)."
      err "  A live brain means the window is NOT open. The window wrapper must stop"
      err "  production first; this harness never stops or restarts anything itself."
      exit 1 ;;
    7)
      log "WINDOW_LIVE_OK: connection refused at $SERVE_METRICS — production down, window state plausible" ;;
    *)
      err "WINDOW_LIVE_REFUSED: probe of $SERVE_METRICS failed ambiguously (curl rc=$rc)."
      err "  Cannot confirm the window is open; refusing rather than guessing."
      exit 1 ;;
  esac
}

# ============================================================================
# PREFLIGHT (read-only): the tree, binaries, pack and prompt sets must exist.
# ============================================================================
preflight() {
  local fail=0 i
  [ -d "$TREE" ]          || { err "PREFLIGHT_FAIL: tree missing: $TREE"; fail=1; }
  [ -x "$BENCH" ]         || { err "PREFLIGHT_FAIL: bench binary missing: $BENCH"; fail=1; }
  [ -x "$ENG" ]           || { err "PREFLIGHT_FAIL: engine binary missing: $ENG"; fail=1; }
  [ -f "$PACK27" ]        || { err "PREFLIGHT_FAIL: 27B pack missing: $PACK27"; fail=1; }
  for i in $(seq 1 "$GREEDY_PROMPTS"); do
    [ -s "$PROMPTS_SRC/id$i.txt" ] || { err "PREFLIGHT_FAIL: greedy prompt id$i.txt missing ($PROMPTS_SRC)"; fail=1; }
  done
  for i in $(seq 1 "$NEEDLE_COUNT"); do
    [ -s "$PROMPTS_SRC/needle$i.txt" ] || { err "PREFLIGHT_FAIL: needle prompt needle$i.txt missing ($PROMPTS_SRC)"; fail=1; }
  done
  if [ -z "$PPL_BASE" ] || [ ! -f "$PPL_BASE" ]; then
    warn "PPL/KLD base not set (TP6_PPL_BASE) — the PPL/KLD gate will be marked NOT-RUN (never fabricated)."
  fi
  if [ -z "$TP6_TOKENIZER_DIR" ]; then
    warn "needle tokenizer dir not set (TP6_TOKENIZER_DIR) — the needle gate will be NEEDLES_NOT-RUN unless pre-tokenized prompts exist."
  fi
  [ "$fail" = 0 ] || die "PREFLIGHT_FAIL (see above)"
  log "PREFLIGHT_OK: tree=$TREE pack present, bench+engine present, prompt sets present"
}

# ============================================================================
# COMMAND BUILDERS — shared by --plan (print) and run (execute), so the printed
# sequence is exactly what a run would issue.
# ============================================================================
acceptance_cmd() { # $1=arm -> ACCEPT_CMD array (fresh-engine cold start per arm)
  ACCEPT_CMD=("$BENCH" --model "$PACK27" -t "$ACCEPT_FIXTURES" -p "$ACCEPT_DEPTH"
    --seed 7 --logs "$OUT/benchlogs/arm$1" -o json --
    --kv int8 --gpu 0,1 --gpu-mode tensor --spec "$ACCEPT_SPEC" --max-context "$ACCEPT_CTX")
}
acceptance_retry_cmd() { # $1=arm -> draft-block retry with a raised max-context
  local mc=$((ACCEPT_DEPTH + 1200))
  ACCEPT_RETRY_CMD=("$BENCH" --model "$PACK27" -t "$ACCEPT_FIXTURES" -p "$ACCEPT_DEPTH"
    --seed 7 --logs "$OUT/benchlogs/arm$1-retry" -o json --set "--max-context $mc" --
    --kv int8 --gpu 0,1 --gpu-mode tensor --spec "$ACCEPT_SPEC")
}
greedy_cmd() { # $1=arm $2=prompt-file -> GREEDY_CMD array
  GREEDY_CMD=("$ENG" --model "$PACK27" --gpu 0,1 --gpu-mode tensor --kv int8
    --max-context "$GREEDY_CTX" --spec "$GREEDY_SPEC" --tokens-file "$2" --max-new 128 --greedy)
}
ppl_cmd() { # $1=arm -> PPL_CMD array (engine flags after the tool's options replace its defaults)
  PPL_CMD=(python3 "$TOOLS/ppl_gate.py" --model "$PACK27" --architecture other
    --base "$PPL_BASE" --out "$R/ppl-$1" --engine-bin "$ENG" --chunks "$TP6_PPL_CHUNKS"
    --gpu-mode tensor --tp 2 --spec "$GREEDY_SPEC")
}
needle_cmd() { # $1=arm $2=token-file -> NEEDLE_CMD array
  NEEDLE_CMD=("$ENG" --model "$PACK27" --gpu 0,1 --gpu-mode tensor --kv int8
    --max-context "$NEEDLE_CTX" --spec "$NEEDLE_SPEC" --tokens-file "$2" --max-new 32 --greedy)
}

# ============================================================================
# --plan: print the fixture matrix + ABBA order + exact command sequence.
# Touches NOTHING (no rig access, no grant, no probe).
# ============================================================================
print_cmd() { printf '  %s\n' "$*"; }
print_plan() {
  verify_abba
  cat <<EOF
============================================================================
TP-6 WIRE-KNOB HARNESS — PLAN (dry run; nothing is executed, nothing touched)
============================================================================
task            : $TASK_ID (root $ROOT_TASK_ID)
knob            : BASALT_TP_WIRE=bf16|fp32 (default bf16 = today's bits)
line            : 27B production ($PACK27)
                  --gpu 0,1 --gpu-mode tensor (TP; CLI-unified = byte-identical to --tp 2)
                  --kv int8 --spec $ACCEPT_SPEC --max-context $ACCEPT_CTX
tree            : $TREE
acceptance      : fixtures [$ACCEPT_FIXTURES] x depth $ACCEPT_DEPTH x spec $ACCEPT_SPEC
numerics gates  : PPL/KLD (ppl_gate.py + --diff) | greedy stability ($GREEDY_PROMPTS prompts) | needles ($NEEDLE_COUNT)
ppl base        : ${PPL_BASE:-<unset — PPL/KLD will be NOT-RUN>}
needle tokens   : ${TP6_TOKENIZER_DIR:-<unset — needles NEED-RUN pre-tokenized prompts or will be NOT-RUN>}

----------------------------------------------------------------------------
ABBA ORDER (enforced by the harness; ABBA_ORDER constant, self-verified):
----------------------------------------------------------------------------
EOF
  local pos=1 arm
  for arm in "${ABBA_ORDER[@]}"; do
    printf '  position %d : arm %s -> wire %-4s (BASALT_TP_WIRE=%s)\n' "$pos" "$arm" "$(arm_wire "$arm")" "$(arm_knob "$arm")"
    pos=$((pos+1))
  done
  cat <<EOF

  A = bf16 wire (knob UNSET = today's bits)   B = fp32 wire (knob=fp32)
  Each arm is a COLD engine start (separate bench/generate invocations); the
  ABBA order cancels clock/drift state across them. A wrong-wire arm is VOID
  (wire_gate greps the engine log's "tensor pair: ... wire <state>" line).

----------------------------------------------------------------------------
FIXTURE MATRIX (per arm, per wire):
----------------------------------------------------------------------------
  gate            fixture / input                     spec  ctx       metric
  acceptance      conv,struct,prose (decode)          $ACCEPT_SPEC  $ACCEPT_CTX  pooled accept %, draft len, decode tok/s
  acceptance      prefill depth $ACCEPT_DEPTH               -      -         prefill tok/s
  numerics/greedy id1..id$GREEDY_PROMPTS (token prompts)    $GREEDY_SPEC  $GREEDY_CTX  ^output-line hashes (cross-arm divergence report)
  numerics/ppl    wikitext KL base chunks x$TP6_PPL_CHUNKS        $GREEDY_SPEC  4096      PPL/KLD rows -> --diff A vs B
  numerics/needle needle1..needle$NEEDLE_COUNT (filled ctx)     $NEEDLE_SPEC  $NEEDLE_CTX  recall of the needle token
  report          per fixture x wire: pooled acceptance (sum accepted/sum drafted),
                  draft length, decode+prefill tok/s, wire-state line, engine commit
                  (must be identical across all four arms = single-variable premise)

----------------------------------------------------------------------------
EXACT COMMAND SEQUENCE (what a granted run would issue, per arm):
----------------------------------------------------------------------------
EOF
  local arm i
  for arm in "${ABBA_ORDER[@]}"; do
    echo "  --- ARM $arm (wire=$(arm_wire "$arm"), BASALT_TP_WIRE=$(arm_knob "$arm")) ---"
    acceptance_cmd "$arm"
    print_cmd "$(printf '%q ' "${ACCEPT_CMD[@]}")"
    echo "      (on 'no room for a draft block': retry)"
    acceptance_retry_cmd "$arm"
    print_cmd "$(printf '%q ' "${ACCEPT_RETRY_CMD[@]}")"
    echo "      (wire gate: grep 'tensor pair:' in $OUT/benchlogs/arm$arm/engine*.log)"
    for i in $(seq 1 "$GREEDY_PROMPTS"); do
      greedy_cmd "$arm" "$PROMPTS_SRC/id$i.txt"
      print_cmd "$(printf '%q ' "${GREEDY_CMD[@]}")"
    done
    if [ -n "$PPL_BASE" ]; then
      ppl_cmd "$arm"
      print_cmd "$(printf '%q ' "${PPL_CMD[@]}")"
    else
      echo "  ppl_gate.py SKIPPED (no TP6_PPL_BASE) — PPL/KLD reported NOT-RUN"
    fi
    for i in $(seq 1 "$NEEDLE_COUNT"); do
      if [ -n "$TP6_TOKENIZER_DIR" ] || [ -s "$OUT/needles/needle$i.tokens" ]; then
        needle_cmd "$arm" "$OUT/needles/needle$i.tokens"
        print_cmd "$(printf '%q ' "${NEEDLE_CMD[@]}")"
      else
        echo "  needle$i SKIPPED (no TP6_TOKENIZER_DIR / no pre-tokenized $OUT/needles/needle$i.tokens) — NEEDLES_NOT-RUN"
      fi
    done
    echo
  done
  echo "  --- COLLECT (after all arms) ---"
  echo "  parse $R/bench-*.json: pooled acceptance per fixture per wire; verify commit+engine_args"
  echo "  identical across arms; report greedy divergence, wire-state lines, ppl --diff, needle recall."
  cat <<EOF

----------------------------------------------------------------------------
GUARDS ENFORCED AT RUN TIME (none of these run under --plan):
----------------------------------------------------------------------------
  1. require_window_grant : refuses unless $GRANT_FILE names task $TASK_ID + a window and is fresh (<= ${GRANT_MAX_AGE_S}s).
  2. require_window_live  : read-only probe of $SERVE_METRICS; refuses if production answers.
  3. guarded_exec         : refuses llm-flip / kill / pkill / systemctl / v1-load|unload.
  This harness never stops/starts production, never edits configs under /root/basalt,
  and spawns only its own bench/engine children (managed by basalt-bench / ppl_gate.py).
============================================================================
EOF
}

# ============================================================================
# --guard-selftest: exercise the guard branches locally; touches NOTHING.
# ============================================================================
guard_selftest() {
  echo "=== guard selftest (no rig access) ==="
  local tmp; tmp=$(mktemp -d)
  local gf="$tmp/grant"

  echo "[1] forbidden-command backstop (guarded_exec):"
  local c
  for c in pkill systemctl kill llm-flip.sh; do
    if ( guarded_exec "$c" -x basalt ) 2>/dev/null; then
      echo "  FAIL: '$c' was NOT refused"; rm -rf "$tmp"; exit 5
    else
      echo "  ok  : '$c' refused"
    fi
  done
  if ( guarded_exec curl -s "http://x/v1/load" ) 2>/dev/null; then
    echo "  FAIL: v1/load URL was NOT refused"; rm -rf "$tmp"; exit 5
  else
    echo "  ok  : v1/load URL refused"
  fi
  # a benign command must pass through
  if ( guarded_exec true ) 2>/dev/null; then echo "  ok  : benign 'true' passes"; else echo "  FAIL: benign command blocked"; rm -rf "$tmp"; exit 5; fi

  echo "[2] window-grant logic (require_window_grant branches; each in a subshell so its exit does not end the test):"
  # 2a: missing grant file -> refuse
  if ( GRANT_FILE="$tmp/nonexistent"; require_window_grant ) >/dev/null 2>&1; then
    echo "  FAIL: missing grant was NOT refused"; rm -rf "$tmp"; exit 5
  else echo "  ok  : missing grant refused"; fi
  # 2b: grant naming the wrong task -> refuse
  printf 'task: t_wrong\nnotes: x\n' > "$gf"
  if ( GRANT_FILE="$gf"; require_window_grant ) >/dev/null 2>&1; then
    echo "  FAIL: wrong-task grant was NOT refused"; rm -rf "$tmp"; exit 5
  else echo "  ok  : wrong-task grant refused"; fi
  # 2c: valid grant (names task + window) -> accept
  printf 'task: %s\nwindow: selftest\n' "$TASK_ID" > "$gf"
  if ( GRANT_FILE="$gf"; require_window_grant ) >/dev/null 2>&1; then
    echo "  ok  : valid grant accepted"
  else
    echo "  FAIL: valid grant was refused"; rm -rf "$tmp"; exit 5
  fi
  # 2d: stale grant -> refuse
  printf 'task: %s\nwindow: selftest\n' "$TASK_ID" > "$gf"
  touch -d "@$(( $(date +%s) - GRANT_MAX_AGE_S - 10 ))" "$gf" 2>/dev/null
  if ( GRANT_FILE="$gf"; require_window_grant ) >/dev/null 2>&1; then
    echo "  FAIL: stale grant was NOT refused"; rm -rf "$tmp"; exit 5
  else echo "  ok  : stale grant refused"; fi

  echo "[3] ABBA enforcement (verify_abba):"
  verify_abba && echo "  ok  : ABBA order + arm->wire mapping verified"

  rm -rf "$tmp"
  echo "=== guard selftest PASSED ==="
}

# ============================================================================
# HELPERS: usage / help
# ============================================================================
usage() {
  cat <<EOF
TP-6 wire-knob numerics + acceptance harness (bf16 vs fp32, ABBA).

Modes:
  --plan             print the fixture matrix + ABBA order + command sequence (touches nothing).
  --guard-selftest   exercise the guard branches locally (touches nothing).
  (default run)      require a window grant, then drive the ABBA arms.

Run requires (env): WINDOW_DIR, and a window grant (TP6_WINDOW_GRANT). Optional:
  BASALT_TP1210_TREE, BASALT_QWEN35_PACK, TP6_PPL_BASE, TP6_TOKENIZER_DIR,
  TP5_PROMPTS, TP6_METRICS_URL, TP6_GRANT_MAX_AGE_S.
EOF
}

# ============================================================================
# ARMS
# ============================================================================

# wire-state gate: the arm's engine log must carry the intended wire state.
wire_gate() { # $1=arm $2=logsdir
  local arm="$1" d="$2" want expect line
  want="$(arm_wire "$arm")"
  case "$want" in
    bf16) expect="wire bf16" ;;
    fp32) expect="wire fp32" ;;
    *)    expect="__never__" ;;
  esac
  line=$(grep -h "tensor pair:" "$d"/engine*.log 2>/dev/null | tail -1)
  if [ -z "$line" ]; then
    warn "ARM $arm WIRE_VOID: no 'tensor pair:' line in $d/engine*.log"
    echo "$arm VOID no-tensor-pair-line" >> "$OUT/wire-lines.txt"
    return 1
  fi
  echo "$arm $line" >> "$OUT/wire-lines.txt"
  if printf '%s' "$line" | grep -q "$expect"; then
    log "ARM ${arm}_WIRE_OK: $line"
    return 0
  fi
  warn "ARM $arm WIRE_VOID: expected '$expect', log says: $line"
  return 1
}

run_acceptance_arm() { # $1=arm — the caller has set/unset BASALT_TP_WIRE for this arm
  local arm="$1" rc=0
  mkdir -p "$OUT/benchlogs/arm$arm"
  log "ARM $arm: acceptance bench [$ACCEPT_FIXTURES] depth $ACCEPT_DEPTH spec $ACCEPT_SPEC"
  acceptance_cmd "$arm"
  guarded_exec "${ACCEPT_CMD[@]}" > "$R/bench-$arm.json" 2> "$R/bench-$arm.err" || rc=$?
  log "BENCH_ARM${arm}_RC=$rc"
  if [ "$rc" != 0 ] && grep -qi "no room for a draft block" "$R/bench-$arm.err" 2>/dev/null; then
    acceptance_retry_cmd "$arm"
    log "BENCH_ARM${arm}_DRAFTBLOCK -> retry (raised max-context)"
    guarded_exec "${ACCEPT_RETRY_CMD[@]}" > "$R/bench-$arm-retry.json" 2> "$R/bench-$arm-retry.err" || rc=$?
    log "BENCH_ARM${arm}_RETRY_RC=$rc"
  fi
  wire_gate "$arm" "$OUT/benchlogs/arm$arm"
}

run_greedy_arm() { # $1=arm — 5 greedy prompts, hash the ^output lines
  local arm="$1" i pf h rc=0
  for i in $(seq 1 "$GREEDY_PROMPTS"); do
    pf="$PROMPTS_SRC/id$i.txt"
    [ -s "$pf" ] || { warn "ARM $arm: greedy prompt $pf missing"; return 1; }
    greedy_cmd "$arm" "$pf"
    guarded_exec "${GREEDY_CMD[@]}" > "$R/greedy-$arm-$i.log" 2>&1 || rc=$?
    log "GREEDY_ARM${arm}_$i_RC=$rc"
  done
  for i in $(seq 1 "$GREEDY_PROMPTS"); do
    h=$(grep -e '^output' "$R/greedy-$arm-$i.log" 2>/dev/null | sha256sum | cut -d' ' -f1)
    echo "greedy $arm $i: ${h:-SHAPE_UNKNOWN}" >> "$OUT/greedy-hashes.txt"
  done
  log "ARM $arm: greedy stability done ($GREEDY_PROMPTS prompts hashed)"
}

run_ppl_arm() { # $1=arm — PPL/KLD through the decode path; NOT-RUN if no base
  local arm="$1" rc=0
  if [ -z "$PPL_BASE" ] || [ ! -f "$PPL_BASE" ]; then
    warn "ARM $arm: PPL_KLD_NOT_RUN — no KL base (set TP6_PPL_BASE); never fabricated"
    echo "$arm NOT-RUN no-base" >> "$OUT/ppl-status.txt"
    return 0
  fi
  mkdir -p "$R/ppl-$arm"
  ppl_cmd "$arm"
  log "ARM $arm: ppl_gate.py (chunks=$TP6_PPL_CHUNKS, TP flags; window-time verify the TP ppl path)"
  guarded_exec "${PPL_CMD[@]}" > "$R/ppl-$arm.log" 2>&1 || rc=$?
  log "PPL_ARM${arm}_RC=$rc"
  echo "$arm RC=$rc" >> "$OUT/ppl-status.txt"
}

# Needle tokenization: encode the needle TEXT prompts into token-id files using
# the pack's tokenizer (tools/tokenizer.py). WINDOW-TIME item: TP6_TOKENIZER_DIR
# must point at the 27B pack's tokenizer/ dir. If it is unset or loading fails,
# the needle gate is NEEDLES_NOT-RUN (the harness never guesses a tokenizer).
# NOTE: this encodes the raw needle text; matching TP-5's serve methodology (chat
# template wrapping) is a window-time fidelity check — pre-tokenized prompts at
# $OUT/needles/needle<N>.tokens are used as-is when present.
tokenize_needles() {
  local i ok=1
  for i in $(seq 1 "$NEEDLE_COUNT"); do
    local src="$PROMPTS_SRC/needle$i.txt" tok="$OUT/needles/needle$i.tokens"
    [ -s "$src" ] || { warn "needle $src missing"; ok=0; continue; }
    [ -s "$tok" ] && continue   # pre-tokenized: use as-is
    if [ -z "$TP6_TOKENIZER_DIR" ]; then
      warn "needle$i: NEEDLES_NOT-RUN — TP6_TOKENIZER_DIR unset and no pre-tokenized $tok"
      ok=0; continue
    fi
    if [ ! -d "$TP6_TOKENIZER_DIR" ]; then
      warn "needle$i: NEEDLES_NOT-RUN — TP6_TOKENIZER_DIR '$TP6_TOKENIZER_DIR' is not a dir"
      ok=0; continue
    fi
    guarded_exec python3 - "$TOOLS" "$TP6_TOKENIZER_DIR" "$src" "$tok" <<'PYEOF'
import json, pathlib, sys
tools_dir, tdir, src, dst = sys.argv[1:5]
sys.path.insert(0, tools_dir)
from tokenizer import Tokenizer
tdir = pathlib.Path(tdir)
ids = json.load(open(tdir / "vocab.json"))            # {token: id}
tokens = [None] * len(ids)
for t, i in ids.items():
    tokens[i] = t
merges = [l.rstrip("\n") for l in open(tdir / "merges.txt") if l.strip()]
tt = tdir / "token_type.json"
types = json.load(open(tt)) if tt.exists() else None
cj = tdir / "tokenizer.json"
cfg = json.load(open(cj)) if cj.exists() else {}
tk = Tokenizer(tokens, merges, types, pre=cfg.get("pre", "qwen35"),
               special_ids=cfg.get("special_ids"))
ids_out = tk.encode(open(src).read())
with open(dst, "w") as f:
    f.write(",".join(map(str, ids_out)))
print("tokenized %s -> %d ids -> %s" % (src, len(ids_out), dst))
PYEOF
    local rc=$?
    if [ "$rc" != 0 ] || [ ! -s "$tok" ]; then
      warn "needle$i: tokenization failed (rc=$rc) — NEEDLES_NOT-RUN for this needle"
      ok=0
    fi
  done
  return $((1 - ok))
}

run_needles_arm() { # $1=arm — generate-mode needle runner; recall of the needle token
  local arm="$1" i rc=0 hits=0
  for i in $(seq 1 "$NEEDLE_COUNT"); do
    local tok="$OUT/needles/needle$i.tokens"
    if [ ! -s "$tok" ]; then
      echo "needle $arm $i: NOT-RUN (no token file)" >> "$OUT/needle-recall.txt"
      continue
    fi
    needle_cmd "$arm" "$tok"
    guarded_exec "${NEEDLE_CMD[@]}" > "$R/needle-$arm-$i.log" 2>&1 || rc=$?
    if grep -qi "${NEEDLE_TOKENS[$((i-1))]}" "$R/needle-$arm-$i.log" 2>/dev/null; then
      echo "needle $arm $i: HIT (${NEEDLE_TOKENS[$((i-1))]})" >> "$OUT/needle-recall.txt"
      hits=$((hits+1))
    else
      echo "needle $arm $i: MISS (rc=$rc)" >> "$OUT/needle-recall.txt"
    fi
  done
  log "ARM $arm: needles recall $hits/$NEEDLE_COUNT"
}

# ============================================================================
# COLLECT: pooled acceptance + cross-arm numerics report (the single-variable
# premise check + the fixture x wire table).
# ============================================================================
collect() {
  log "=== COLLECT: pooled acceptance per fixture per wire + cross-arm numerics ==="
  [ -d "$R" ] || { warn "no results dir $R — nothing to collect"; return 0; }
  python3 - "$R" "$OUT" <<'PYEOF'
import json, pathlib, sys, glob, os
R, OUT = sys.argv[1], sys.argv[2]
fixtures = ["conv", "struct", "prose"]
arms = ["A", "B"]
wire = {"A": "bf16", "B": "fp32"}

def load(p):
    try:
        return json.load(open(p))
    except Exception as e:
        return None

# --- single-variable premise: commit + engine_args identical across arms ---
commits, eargs = {}, {}
for arm in arms:
    for suf in ("", "-retry"):
        j = load(f"{R}/bench-{arm}{suf}.json")
        if not j:
            continue
        commits.setdefault(arm, set()).add(str(j.get("commit", "?")))
        eargs.setdefault(arm, set()).add(str(j.get("engine_args", "?"))[:120])
print("== single-variable premise (commit / engine_args per arm) ==")
allc = set()
for arm in arms:
    c = commits.get(arm, set()); e = eargs.get(arm, set())
    allc |= c
    print(f"  arm {arm} ({wire[arm]}): commit={sorted(c) or 'NONE'} engine_args~{sorted(e)[:1]}")
if len(allc) > 1:
    print("  WARNING: commit differs across arms — arms are NOT the same binary; numbers are not comparable")
else:
    print(f"  ok: identical commit across arms ({sorted(allc)})")

# --- pooled acceptance per fixture per wire ---
print("== pooled draft acceptance per fixture per wire (sum accepted / sum drafted) ==")
for arm in arms:
    j = load(f"{R}/bench-{arm}.json") or load(f"{R}/bench-{arm}-retry.json")
    if not j:
        print(f"  arm {arm} ({wire[arm]}): NO BENCH JSON")
        continue
    res = j.get("results", [])
    for fx in fixtures:
        drafted = accepted = 0
        dlen_num = dlen_den = 0
        ts_vals = []
        for r in res:
            if str(r.get("test", "")) == f"tg {fx}":
                drafted += int(r.get("drafted", 0) or 0)
                accepted += int(r.get("accepted", 0) or 0)
                w = int(r.get("windows", 0) or 0)
                if w:
                    dlen_num += int(r.get("drafted", 0) or 0); dlen_den += w
                if r.get("tok_s") is not None:
                    ts_vals.append(float(r["tok_s"]))
        if drafted:
            acc = 100.0 * accepted / drafted
            dlen = (dlen_num / dlen_den) if dlen_den else 0.0
            ts = sum(ts_vals) / len(ts_vals) if ts_vals else 0.0
            print(f"  arm {arm} ({wire[arm]}) {fx:6s}: acceptance {acc:6.2f}%  "
                  f"({accepted}/{drafted})  draft_len {dlen:.2f}  decode_tok_s {ts:.1f}")
        else:
            print(f"  arm {arm} ({wire[arm]}) {fx:6s}: no drafted drafts recorded")

# --- greedy divergence across arms (expected at reduction-order scale) ---
print("== greedy stability: cross-arm ^output hashes ==")
gh = pathlib.Path(OUT) / "greedy-hashes.txt"
if gh.exists():
    lines = [l.strip() for l in gh.read_text().splitlines() if l.strip()]
    by = {}
    for l in lines:
        parts = l.split()
        if len(parts) >= 3:
            by.setdefault(parts[1], {})[parts[2].rstrip(":")] = parts[-1]
    for i in range(1, 6):
        a = by.get("A", {}).get(str(i), "MISSING"); b = by.get("B", {}).get(str(i), "MISSING")
        same = "SAME" if (a == b and a not in ("MISSING", "SHAPE_UNKNOWN")) else "DIVERGE/UNKNOWN"
        print(f"  prompt {i}: A={a[:16]} B={b[:16]} -> {same}")
    print("  (cross-wire divergence at reduction-order scale is EXPECTED — report, not a failure)")
else:
    print("  no greedy-hashes.txt")

# --- wire-state lines ---
print("== wire-state lines (the config line every number carries) ==")
wl = pathlib.Path(OUT) / "wire-lines.txt"
if wl.exists():
    for l in wl.read_text().splitlines():
        if l.strip():
            print("  " + l.strip())
else:
    print("  no wire-lines.txt")

# --- PPL/KLD status ---
print("== PPL/KLD status ==")
ps = pathlib.Path(OUT) / "ppl-status.txt"
if ps.exists():
    for l in ps.read_text().splitlines():
        if l.strip():
            print("  " + l.strip())
    print("  to compare arms: python3 tools/ppl_gate.py --diff <A>/rows.tsv <B>/rows.tsv")
else:
    print("  no ppl-status.txt")

# --- needle recall ---
print("== needle recall ==")
nr = pathlib.Path(OUT) / "needle-recall.txt"
if nr.exists():
    for l in nr.read_text().splitlines():
        if l.strip():
            print("  " + l.strip())
else:
    print("  no needle-recall.txt")
PYEOF
  log "=== collect done — results go to the kanban task comment (t_a986ef97 / root t_080653bf) ==="
}

# ============================================================================
# MAIN
# ============================================================================
main() {
  case "$MODE" in
    help) usage; exit 0 ;;
    plan) print_plan; exit 0 ;;
    guard-selftest) guard_selftest; exit 0 ;;
    run)
      verify_abba                 # the ABBA order is enforced + self-checked before anything else
      require_window_grant        # GUARD 1 — refuses outside a granted window (first gate)
      require_window_live         # GUARD 2 — production must be down
      preflight                   # read-only tree/binary/pack/prompt checks
      mkdir -p "$R" "$OUT/benchlogs" "$OUT/prompts" "$OUT/needles"
      # record the config line (arch doc §8.8 bench/measure honesty)
      {
        echo "tree_tip=$(git -C "$TREE" rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "pack=$PACK27"
        echo "bench=$BENCH"
        echo "abba=${ABBA_ORDER[*]}"
      } > "$OUT/run-manifest.txt"
      log "=== TP-6 wire ABBA: ${ABBA_ORDER[*]} (A=bf16 unset, B=fp32) ==="
      local arm i
      for arm in "${ABBA_ORDER[@]}"; do
        case "$(arm_knob "$arm")" in
          unset) unset BASALT_TP_WIRE ;;
          *)     export BASALT_TP_WIRE="$(arm_knob "$arm")" ;;
        esac
        log "=== ARM $arm (wire=$(arm_wire "$arm"), BASALT_TP_WIRE=$(arm_knob "$arm")) ==="
        run_acceptance_arm "$arm" || warn "arm $arm: acceptance/wire gate failed — numbers VOID for this arm"
        run_greedy_arm "$arm"    || warn "arm $arm: greedy stability incomplete"
        run_ppl_arm "$arm"
        if tokenize_needles; then
          run_needles_arm "$arm"
        else
          warn "arm $arm: needles NEED-RUN (tokenization unavailable) — recorded, not fabricated"
        fi
      done
      collect
      log "=== TP-6 wire ABBA complete ==="
      ;;
  esac
}

main "$@"