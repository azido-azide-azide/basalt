// include/basalt/model/tp_link.hpp - the two-GPU tensor-parallel link: P2P or host-memory FP32 all-reduce transport
// for gpu-mode tensor (architecture/multi-gpu.md). Shared layer, as card_link is for peer mode: the link, the pair's
// sync buffers and the all-reduce live here; a model's tensor hooks place the work around them.
#pragma once

#include <cstdint>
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
    // (or the sampler's top-k order keys) to rank 0, which merges and samples.  Present when the pair was allocated
    // with an inbox of 65536 floats or more (the verifier's pair); null otherwise.
    uint64_t* head_epoch = nullptr;      ///< local VRAM [1], bumped by the pushing kernel
    uint64_t* head_sig = nullptr;        ///< [1] written by the peer (local VRAM under P2P, the host region under Host)
    uint64_t* peer_head_sig = nullptr;   ///< the peer's head_sig
    uint32_t* head_arrive = nullptr;     ///< local VRAM [1], the push grid's arrival counter
    uint64_t* my_head_topk = nullptr;    ///< rank 0 only: [kSlots * kHeadMaxT * kHeadSub * kHeadMaxK] keys the peer pushes
    uint64_t* peer_head_topk = nullptr;  ///< rank 1's view of rank 0's my_head_topk
    uint64_t* head_r0_arg = nullptr;     ///< rank 0 only, local VRAM: [kHeadMaxT * kHeadSub] its own per-slice best keys
    uint32_t* head_row_arr = nullptr;    ///< rank 0 only, local VRAM: [kHeadMaxT] the finish kernel's per-row arrivals

    uint32_t* h_abort = nullptr;      ///< mapped host [1], shared by both ranks: ends every wait of the pair
    uint32_t* h_timeout = nullptr;    ///< mapped host [1], shared: a wait gave up, the pair failed

    bool valid() const { return dev >= 0 && my_epoch != nullptr && my_sig != nullptr && peer_sig != nullptr; }
};

/// Allocates the pair's sync buffers for dev0 (rank 0) and dev1 (rank 1) over `link`; the inboxes hold
/// `max_f32_elems` FP32 a slot. Fails with `err` when a card refuses the memory. Peer access between the two cards
/// must already be enabled (core::enable_peer_access) for the P2P link.
bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, uint64_t max_f32_elems, TpLink link, std::string& err);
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

}  // namespace basalt::model