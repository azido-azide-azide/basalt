// include/basalt/model/tp_link.hpp - the two-GPU tensor-parallel link: P2P or host-memory FP32 all-reduce transport
// for gpu-mode tensor (architecture/multi-gpu.md). Shared layer, as card_link is for peer mode: the link, the pair's
// sync buffers and the all-reduce live here; a model's tensor hooks place the work around them.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace basalt::model {

/// The link two cards use: P2P when CUDA reports peer access both ways, else host memory. `force` "p2p" or "host"
/// (--diag-tensor-link) picks one; a forced P2P the pair does not have fails with `err`.
enum class TpLink { P2P, Host };

bool tp_link_choose(int dev0, int dev1, const std::string& force, TpLink& link, std::string& err);
const char* tp_link_name(TpLink link);

/// One rank's half of the pair's sync state. Posted writes (PUSH) into a 4-slot ring of FP32 inboxes with
/// system-scope release/acquire monotonic epoch flags, so a captured CUDA graph replays without host updates: under
/// TpLink::P2P the inboxes and the signal sit in the rank's own VRAM (the peer writes through peer access); under
/// TpLink::Host in one mapped pinned host region both cards address. The kernels are the same, only the addresses
/// differ.
struct TpSync {
    static constexpr int kSlots = 4;    ///< the ring's slots: an epoch of ep uses slot ep & (kSlots - 1)
    static constexpr int kHeadMaxT = 16;   ///< window rows the LM-head hand-off covers
    static constexpr int kHeadSub = 8;    ///< the vocab is spread over this many slices per row
    static constexpr int kHeadMaxK = 64;   ///< top-k keys a slice's inbox holds
    static constexpr int kMaxSlices = 8;   ///< the sliced prompt all-reduce's per-epoch slice events

    int dev = -1;
    int peer_dev = -1;
    int rank = 0;                     ///< 0 or 1
    TpLink link = TpLink::P2P;
    uint64_t max_f32_elems = 0;       ///< per-slot FP32 capacity; an all-reduce of more goes in inbox-sized pieces

    uint8_t* h_region = nullptr;      ///< the pair's mapped pinned region (abort, timeout, signals; inboxes under Host)
    uint64_t* my_epoch = nullptr;     ///< local VRAM [1], monotonic counter, bumped by the all-reduce kernel
    uint64_t* my_sig = nullptr;       ///< [1] written by the peer (local VRAM under P2P, the host region under Host)
    uint64_t* peer_sig = nullptr;     ///< the peer's my_sig
    uint32_t* arrive_cnt = nullptr;   ///< local VRAM [1], the multi-block kernel's arrival counter
    uint64_t* local_ready = nullptr;  ///< local VRAM [1], the multi-block kernel's broadcast flag
    float* my_recv_f32 = nullptr;     ///< [kSlots * max_f32_elems] (local VRAM under P2P, the host region under Host)
    float* peer_recv_f32 = nullptr;   ///< the peer's my_recv_f32
    // The LM head's own epoch/signal pair, separate from the all-reduce's: rank 1 pushes its vocab slice's logits
    // (or the sampler's top-k order keys, or the drafter's top-k lists) to rank 0, which merges and samples.  Every
    // pair carries them; the top-k inbox and the finish kernel's scratch only come with an inbox of 65536 floats or
    // more (the verifier's pair).
    // v93: the eager full-logits resample pair (tp_push_logits_f32 / tp_wait_logits) gets its OWN
    // handshake words: sharing head_epoch/head_sig/head_arrive with the in-graph topk pair let two
    // differently-sized grids (16 vs 8xT) interleave on ONE arrival counter - the 8xT gate never
    // completed, the epoch thrashed 1-2, and every window merged a stale topk slot.
    uint64_t* logit_epoch = nullptr;
    uint64_t* logit_sig = nullptr;
    uint32_t* logit_arrive = nullptr;
    uint64_t* peer_logit_sig = nullptr;
    uint64_t* head_epoch = nullptr;      ///< local VRAM [1], bumped by the pushing kernel
    uint64_t* head_sig = nullptr;        ///< [1] written by the peer (local VRAM under P2P, the host region under Host)
    uint64_t* peer_head_sig = nullptr;   ///< the peer's head_sig
    uint32_t* head_arrive = nullptr;     ///< local VRAM [1], the push grid's arrival counter
    uint64_t* my_head_topk = nullptr;    ///< rank 0 only: [kSlots * kHeadMaxT * kHeadSub * kHeadMaxK] keys the peer pushes
    uint64_t* peer_head_topk = nullptr;  ///< rank 1's view of rank 0's my_head_topk
    uint64_t* head_r0_arg = nullptr;     ///< rank 0 only, local VRAM: [kHeadMaxT * kHeadSub] its own per-slice best keys
    uint32_t* head_row_arr = nullptr;    ///< rank 0 only, local VRAM: [kHeadMaxT] the finish kernel's per-row arrivals

    // The sliced prompt all-reduce (tp_sliced_*): a reduce-scatter of the FP32 partials' halves, then an all-gather
    // of the BF16 sums, so a prompt's per-row work overlaps the link (3 bytes an element each way instead of 4).
    // Present when the pair was allocated with a sliced area (sliced_elems > 0: the prompt pair).  This rank's FP32
    // sends run on their own copy stream, so the caller's per-slice work overlaps the copies still in flight; the
    // receive areas are flat [rows][row_elems], apart from the all-reduce inboxes, so a peer ahead by an all-reduce
    // never writes into a slice still being read.
    float* my_recv_sl = nullptr;            ///< [sl_elems] FP32: the peer's partial of this rank's columns
    float* peer_recv_sl = nullptr;          ///< the peer's my_recv_sl
    float* sl_stage = nullptr;              ///< host memory only: [sl_elems / 2] FP32 in VRAM - this rank's columns of
                                            ///< my_recv_sl brought over by the copy engine before the sum reads them
    uint16_t* my_recv_ag = nullptr;         ///< [sl_elems] BF16: the peer's sums of its columns
    uint16_t* peer_recv_ag = nullptr;       ///< the peer's my_recv_ag
    int64_t sl_elems = 0;
    mutable uint64_t sl_epoch = 0;          ///< host epoch of the sliced all-reduces
    void* sl_copy = nullptr;                ///< local cudaStream_t of this rank's sends
    void* sl_sum = nullptr;                 ///< local cudaStream_t of this rank's sums
    void* sl_ag = nullptr;                  ///< local cudaStream_t of the copies of the peer's sums into `out16`
    void* sl_in_ev[kMaxSlices] = {};        ///< local: slice s of the partial is written (recorded on the caller's stream)
    void* sl_sent_ev[kMaxSlices] = {};      ///< local: slice s of this rank's partial has landed in the peer's area
    void* sl_sum_ev[kMaxSlices] = {};       ///< local: slice s's sums are in `out16` and the peer's area
    void* sl_ag_ev[kMaxSlices] = {};        ///< local: slice s of the peer's sums has landed in `out16`
    void* sl_used_ev = nullptr;             ///< local: this rank's sliced reads are done (recorded at tp_sliced_end)
    void* peer_sl_sent_ev[kMaxSlices] = {}; ///< the peer's sl_sent_ev
    void* peer_sl_sum_ev[kMaxSlices] = {};  ///< the peer's sl_sum_ev
    void* peer_sl_used_ev = nullptr;        ///< the peer's sl_used_ev
    void* dma_bar = nullptr;                ///< the prompt pair's shared 2-rank host rendezvous (three cells)

    uint32_t* h_abort = nullptr;      ///< mapped host [1], shared by both ranks: ends every wait of the pair
    uint32_t* h_timeout = nullptr;    ///< mapped host [1], shared: a wait gave up, the pair failed

    bool valid() const { return dev >= 0 && my_epoch != nullptr && my_sig != nullptr && peer_sig != nullptr; }
};

/// Allocates the pair's sync buffers for dev0 (rank 0) and dev1 (rank 1) over `link`; the inboxes hold
/// `max_f32_elems` FP32 a slot.  `sliced_elems` > 0 gives the pair the sliced prompt all-reduce's receive areas
/// (that many FP32/BF16 elements) and its three streams and events; such a pair carries no head inbox.  Fails with
/// `err` when a card refuses the memory. Peer access between the two cards must already be enabled
/// (core::enable_peer_access) for the P2P link.
bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, uint64_t max_f32_elems, int64_t sliced_elems, TpLink link,
                   std::string& err);
/// Frees the pair's sync buffers.
void tp_sync_free(TpSync pair[2]);

/// Signals the abort word so any spinning wait of the pair exits cleanly.
void tp_sync_abort(const TpSync& sync);
/// True when a wait of the pair timed out or the abort word is up: the window that ran it failed.
bool tp_sync_timed_out(const TpSync& sync);
/// After a failed window: raises the abort word, waits up to `wait_ms` for both cards to finish, then zeroes the
/// pair's counters, flags and epochs and clears the abort and timeout words, so the next all-reduce starts as the
/// first did. True (nothing to do) when the pair did not fail; false with `err` when a card did not finish in time
/// or reports an error: the cards no longer agree, and the engine ends.
bool tp_sync_recover(TpSync pair[2], int wait_ms, std::string& err);

/// Inbox-sized pieces an all-reduce of `n_elems` goes in (0 when n_elems is 0; 1 when it fits the inbox).
inline uint64_t tp_piece_count(uint64_t n_elems, uint64_t cap) {
    if (n_elems == 0 || cap == 0) return 0;
    return (n_elems + cap - 1) / cap;
}

/// Deterministic 2-GPU FP32 all-reduce (`out = rank0_in + rank1_in`, in-place safe). `n_elems` must be divisible
/// by 4; more than the inbox holds goes in tp_piece_count() pieces, each its own epoch, in order. The sum is rank
/// 0's partial plus rank 1's on BOTH ranks (IEEE addition commutes exactly, so both ranks hold the same bits).
void tp_allreduce_f32(const float* in_local, float* out, uint64_t n_elems, const TpSync& sync, void* stream);

// ---- the LM head's hand-off over the same link (tp_head.cu).  `sync` must carry the head fields (an inbox of
// 65536 floats or more at allocation).  Rank 1 pushes, rank 0 merges; the epoch/signal protocol is the all-reduce's.

/// Rank 1: push its [T x r1] logits row-major into the peer's `peer_logits_dst[t * ld_dst + r]`, then signal.
void tp_push_logits_f32(const float* local_y, float* peer_logits_dst, int T, int r1, int ld_dst, const TpSync& sync,
                        void* stream);
/// Rank 0: wait for the peer's push of the epoch the next push would bump (the PDL wait of a head merge).
void tp_wait_logits(const TpSync& sync, void* stream);
/// Rank 1: push its slice's logits, or — with `keep_d` in 1..kHeadMaxK — the sampler's top-`keep` order keys per
/// (row, slice) instead of the floats (the greedy hand-off). `r0` is the global id of the slice's first column.
void tp_head_push(const float* local_y, float* peer_logits_dst, const int32_t* keep_d, int T, int r0, int r1,
                  int ld_dst, const TpSync& sync, void* stream);
/// Rank 0: merge the peer's keys (or its rows over host memory) into `head_logits` and record each row's argmax
/// in `m_out`; with `keep_d` in 1..kHeadMaxK the rows' top-k candidates become exact, the rest stay -inf.
void tp_v85_seed(uint64_t* word);   // v85 DIAG
bool tp_head_is_finish_kernel(const void* f);
bool tp_head_is_push_kernel(const void* f);
void tp_head_finish(float* head_logits, int32_t* m_out, const float* r1_rows, const int32_t* keep_d, int T, int r0,
                    int n_vocab, const TpSync& sync, void* stream);
/// Gather `n_rows` int8 head-plane rows (`row_ids`, negative: zeros) with their scales into a fresh plane.
void tp_gather_i8_rows(const uint8_t* src_planes, const float* src_scales, const int32_t* row_ids, int n_rows,
                       int hidden, uint8_t* dst_planes, float* dst_scales, void* stream);
/// The drafter head's top-k lists: rank 1 pushes its (id, score) pairs remapped to global ids, rank 0 merges.
void tp_dflash2_push_lp(const float* local_lp, const int32_t* row_ids, float* peer_lp, int columns, int block,
                        int per, int stride, int top_k, const TpSync& sync, void* stream);
void tp_dflash2_merge_lp(float* lp, const float* r1_lp, int columns, int block, int per, int stride, int top_k,
                         const TpSync& sync, void* stream);

// ---- the sliced prompt all-reduce (tp_link.cu).  A pair allocated with sliced_elems > 0.  Both ranks call the same
// sequence from their own host threads; the epoch advances on each.  Per epoch: `begin` records the partial's slices
// (the optional `produce` writes them, on `stream`, as each is ready), sends this rank's column half of every slice
// to the peer, sums this rank's columns (rank 0's partial first, rounded to BF16 once) into `out16` and the peer's
// all-gather area, and copies the peer's sums of its columns into `out16`.  `slice` waits one slice's sum and
// all-gather and returns its `out16` rows; `end` records the reads' completion.  The FP32 sends are copies and the
// BF16 sums are the sum kernel's stores: into the peer's VRAM over P2P, or into the host region.

/// One sliced all-reduce in flight: the partial's rows and the sums' rows.
struct TpSliced {
    const float* in = nullptr;
    uint16_t* out16 = nullptr;
    int rows = 0, row_elems = 0, slices = 0;
    bool live = false;   ///< false when the sync was aborted: the slices return the partial rows unsummed
};
/// True when the pair's receive areas hold `rows` rows of `row_elems` (a multiple of 8).
bool tp_sliced_fits(const TpSync& sync, int rows, int row_elems);
/// The slice count `begin` uses for `rows`: slices of 2048 rows, at most four, and never below 257 rows (the fp8 hc
/// down product takes one schedule above 256 tokens, so a bigger slice keeps its bits).
int tp_sliced_count(int rows);
/// Slice s's rows: [rows * s / slices, rows * (s + 1) / slices).
void tp_sliced_rows(const TpSliced& p, int s, int& r0, int& nr);
/// Starts the epoch: `produce(r0, nr)` writes the partial's slice rows on `stream` (null: they are there), then the
/// sends, sums and all-gather are queued across the pair's streams.  A rendezvous that saw the abort returns
/// `live = false` (the slices then return the partial rows unsummed; the run fails at its finish).
TpSliced tp_sliced_begin(const float* in_local, uint16_t* out16, int rows, int row_elems, const TpSync& sync,
                         void* stream, const std::function<void(int r0, int nr)>& produce = {});
/// `stream` waits slice s's sum and all-gather; the pointer is its `out16` rows.
const uint16_t* tp_sliced_slice(const TpSliced& p, int s, const TpSync& sync, void* stream);
/// Records the caller's reads of `out16` (the receive areas' next write waits on it) and the last send (the next
/// write of `in_local` waits on it).
void tp_sliced_end(const TpSliced& p, const TpSync& sync, void* stream);

}  // namespace basalt::model