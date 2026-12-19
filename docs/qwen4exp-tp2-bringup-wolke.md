# Qwen4-35B-A3B two-card tensor parallelism — bring-up report (wolke rig)

**Branch:** `q4exp-tp2-clean` (this tree) = Basalt `v0.9.0` (upstream `72a72749b`) ⊕ the q4exp
two-card TP2 implementation of upstream **PR #2402** (head `9cfdec280`, squashed) ⊕ merge
resolutions + fork-side fixes described below.
**Validated on:** 2× RTX 5060 Ti 16 GB (PCIe Gen4 x8, `nvidia-persistenced`, patched
aikitoria 615.78.08-p2p driver, `iommu=pt`), Ryzen 9 3900X, 128 GB DDR4, PVE LXC (CT132).
**Result:** coherent + deterministic TP2 serving with `spec: 8` (DFlash2 per-card half-drafter);
prefill 420–570 tok/s, decode 2.0–3.9 ms/tok (~250–500 tok/s) at 32k ctx — ≈3× peer-mode prefill,
byte-identical greedy outputs plain-vs-spec.

---

## 1. What "TP" means here (geometry)

Plain tensor parallelism across exactly 2 ranks, no expert parallelism, no sequence parallelism:

- **Attention:** 16 query heads → 8 per card (2 KV heads split), output projection row-sharded;
  the two FP32 partial sums are reduced after every half-layer.
- **Dense/MoE FFNs:** every expert is *halved* (`n_ff 512 → 256/GPU`), never dealt whole:
  `10240 half-experts/GPU (8.44 GiB)`, 100 % resident on both ranks (load-verified: `TP=2 MoE
  tensor-parallel`, `TP=2 MoE residency ... 0 misses`).
- **LM head:** int8 head row-split at a 128-row boundary — `rank 0 [0,124160) / rank 1
  [124160,248320)` — each rank computes its half, rank-1 publishes either its top-k list or
  full rows to rank 0, which merges before sampling.
- **DFlash2 drafter:** half per card, with its own TP-aware captured draft graph
  (`dflash2: captured TP=2 draft graph (block=8, layers=5, pdl=on)`).
- **Transport:** `tp_allreduce_f32` — a graph-replayable epoch-flag ring (4 slots): each rank
  writes its FP32 partial into the peer's inbox (P2P `st.global.wt` stores; pinned-host staging
  variant via `--diag-tensor-link host`), release-publishes a per-slot epoch, spin-waits its own,
  sums in a *fixed add order* so both cards hold bit-identical sums. Prefill uses a sliced
  reduce-scatter + all-gather over copy-engine DMAs. Link choice logs one of
  `TP=2 sync over P2P|host memory ready`.

## 2. Hard requirements (engine-enforced)

1. **Exactly 2 GPUs, `--serve`, same compute capability** (`sm_120` pair OK).
2. **Pack must carry the 8-bit weight copies**: `dense_i8` (int8 rows + per-row scales for the
   dense projections *and* the hyper-connection matrices), `hc_fp8`, `head_i8`.
   `gpu-mode tensor` refuses packs without them — **see §5 for why this gate matters.**
3. Each hyper-connection matrix may live in **exactly one** weight pool: `dense_i8` and
   `hc_fp8` together require the `--one-copy` normalization pass (runtime check:
   `hc_fp8: blk.0.hc_attn_down.weight is in the dense pool too`).
4. `--drafter dmtp` (MTP drafting) is **not supported under tensor mode**; DFlash2 is the
   supported drafter.

## 3. Pack recipe (validated, minutes thanks to ZFS CoW)

```bash
cp <nvfp4-headi8 pack>.basalt base.basalt                    # CoW copy
convert.py --checkpoint <orig HF ckpt> --dense-i8 both \
        --into base.basalt --undo-dir <empty dir> --workers 6 # adds dense_i8
convert.py --checkpoint <ckpt> --splice base.basalt \
        --hc-fp8 --out step2.basalt                           # adds hc_fp8
convert.py --splice step2.basalt --one-copy \
        --out Qwen4-TP2-ready.basalt                          # hc only in hc_fp8
```
Load line to look for: `TP=2: sharded dense_i8 (684 MiB/GPU)` — **not**
`native GGUF fallback` (see §5).

## 4. Code areas changed by this branch (vs plain v0.9.0)

- **Transport** `src/models/qwen4exp/kernels/{tp_allreduce.cu,tp_head.cu,tp_sync.cuh}`:
  epoch-ring all-reduce kernels, head push/finish kernels, sliced prompt reduce, link
  negotiation + abort/reset paths (`tp_sync_recover`, timeout flags, bounded spins).
- **Weight loading / sharding** `src/models/qwen4exp/load/{dense_i8,sessions,cache_size,
  engine_run,weights,cache_fill,layer_plan}.cpp`, `src/core/weights.cpp`: TP=2 geometry
  validation, int8 column/row sharding per kind (`TpShardKind`: RowHalf/ColHalf/RowGdnQkv/
  RowGdnGate/ColGdnOut/Replicate), rank-1 sessions, head_i8 split + room checks, MoE half-expert
  deal with residency report.
- **Decode/verify** `src/models/qwen4exp/decode/verify/{execution,record_head,record_layer,
  record_moe,sampling,batch_execution,expert_*}.cpp`, `serve/{verify,prompt}.cpp`: rank-paired
  window capture/replay (`TpPeer` second engine), per-layer all-reduce insertion, distributed
  head (top-k inbox under a `head_keep` policy, full-row push when sampling/penalties need it,
  exact-again re-push), dual-ring serve polling (a rank parked on the all-reduce must not be
  waited on by the host loop), `tp_sync_timed_out` window guard.
- **Prefill** `src/models/qwen4exp/prefill/*`: sliced per-layer all-reduce over 3 streams +
  copy-engine DMAs, FP32 amax exchange for full-row activation scales, chunk selection under TP.
- **Drafter** `src/models/qwen4exp/decode/dflash2*.cpp`: sharded draft-head load, rank-1-first
  commits, per-matmul all-reduces, top-k logit-list push/merge (`tp_dflash2_push_lp`).
- **Flags/docs**: `--gpu-mode tensor` acceptance for qwen4exp (upstream reserves the mode; this
  model runs it), `--diag-tensor-link p2p|host`, generated flag tables (`tools/flags/gen.py`).
- **Fork-side fixes in this branch:**
  - `q4exp(tp2): tp2_shard_native against the merged TpShardKind enum` (compile fix after
    merging our Path-1 picks onto the renamed enum).
  - Merge-conflict semantics in `execution.cpp`: upstream had moved the early-sampler block
    behind `head_err` handling in v0.9.0; the TP hook (zero-doorbell handoff raised right after
    graph launch) and the sampler move were reconciled to a single sampling site with
    `tp_sync_`-conditional stream queries; `tp_sync_timed_out` guard added beside `head_err`.
  - `cache_size.cpp`: kept upstream's `gpu_mem_info_after_reserve` accounting and re-applied
    the PR's rule that under TP2 the prefill chunk is chosen at load, so the pre-auto ceiling
    is not charged.

## 5. The defect class this branch documents (important)

**Symptom:** `gpu-mode tensor` serving a pack *without* `dense_i8`/`hc_fp8` via the Path-1
native-GGUF fallback: full speed, coherent-looking configs, **garbled output from the first
sampled token** (position-0 logits flattened; distribution nearly uniform). Reproduced across
three independent TP implementations (our `tp-moe-z-1216` line, the pre-merge PR lineage, and
this merge with Path-1) — i.e. it is a property of feeding native-quant GGUF blocks through the
TP2 shard path, not of any one branch. Peer and split modes on the same packs/machine are
coherent, which pins it to the TP2 weight-sharding fallback specifically.

**Status:** this tree carries Path-1 (loads any pack) — useful for diagnostics, **a footgun for
production**. Recommendation: treat packs lacking `dense_i8`+`hc_fp8` as unsupported for
`gpu-mode tensor` (upstream's gate), or at least require an explicit
`--diag-allow-native-tp-fallback`-style opt-in. Candidate upstream feedback for PR #2402.

## 6. Validation matrix (this machine, `spec: 0` unless noted, greedy)

| shape | result |
|---|---|
| peer mode, MXFP8 pack (prod baseline) | coherent |
| split mode, NVFP4-headi8 | coherent, 193 ptok/s prefill |
| tensor, headi8 pack (no dense_i8) — Path-1 fallback | **salad** (all three lineages) |
| tensor + `tp_allreduce_parity` (incl. abort/stress) | all green |
| **tensor, TP2-ready pack (§3), spec 0** | **coherent** — 391/Tokyo/step-by-step/rhyme; 5.1–5.5 ms/tok; repeat-probe md5-identical |
| **tensor, same pack, spec 8 (DFlash2)** | **coherent, byte-identical to spec 0**; 2.0–3.9 ms/tok (up to 2.7× decode) |

Not validated here: MXFP8 pack through native TP (loads > 30 min, same fallback class ⇒ treated
as unsupported); `--diag-tensor-link host` on the correct pack (p2p/host produced identical
salad on the fallback class, identical-by-construction on the good path is expected but unproven).

## 7. Open items

- Upstream feedback (drafted, unpublished): silent native fallback corruption (§5); shared
  `head_epoch` word incremented by both `tp_wait_logits_kernel` and the push publish path
  (multiplexing hazard our v92-era census proved on a sibling architecture).
- Prod integration: swap the q4exp picker slot to the TP2-ready pack + this engine via
  `llm-flip` (ops decision).
- Whole-expert EP layouts (the `tp-moe-z` idea) remain untested against this TP baseline;
  revisit only when capacity, not width, binds.
