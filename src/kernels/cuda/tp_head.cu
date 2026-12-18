// src/kernels/cuda/tp_head.cu - the two-GPU LM-head hand-off over the TP link (include/basalt/model/tp_link.hpp):
// rank 1 pushes its vocab slice's logits - or the sampler's top-k order keys - to rank 0, which merges and samples.
// The epoch/signal protocol is the all-reduce's (tp_sync.cuh); the head keeps its own epoch pair so a head push and
// an all-reduce never wait on each other's flags.
#include <cstdlib>
#include "basalt/model/tp_link.hpp"

#include "basalt/kernels/pdl.hpp"
#include "tp_sync.cuh"

#include <cub/block/block_merge_sort.cuh>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::model {
namespace {

using namespace tp_detail;

constexpr int kHeadBlk = 256;   // the head grids' block size; kHeadSub warps worth of lanes reduce through smem

// The last block of a push grid publishes the epoch: every block's thread 0 adds itself to head_arrive, and the
// gridDim-th one resets the counter, bumps head_epoch and releases the peer's head signal.
__device__ uint64_t v85_epoch;   // v85 DIAG: same role, module memory (atomic-proven path)
__device__ __forceinline__ void v97_wait_tags(const uint64_t* tags, int t, uint64_t ep,
                                              const uint32_t* abort_f, uint32_t* timeout_f,
                                              const uint64_t* sig) {
    const uint64_t t0 = clock64();
    uint32_t spins = 0;
    for (;;) {
        bool ready = true;
        for (int sq = 0; sq < TpSync::kHeadSub; ++sq)
            if (ld_cg_u64(tags + (size_t) t * TpSync::kHeadSub + sq) < ep) { ready = false; break; }
        if (ready || ld_cg_u64(sig) >= ep) return;   // v98: monotone tags, legacy sig as fallback gate
        if ((++spins & 1023u) == 0u &&
            (*reinterpret_cast<const volatile uint32_t*>(abort_f) != 0u || (clock64() - t0) > kTimeoutCycles)) {
            give_up(abort_f, timeout_f);
            return;
        }
    }
}

__device__ __forceinline__ void publish_epoch(uint32_t expected_blocks, uint64_t ep, uint32_t* head_arrive,
                                              uint64_t* head_epoch, uint64_t* peer_head_sig) {
    if (threadIdx.x == 0)
        printf("v85 ARRIVE grid={%d,%d} blk={%d,%d} exp=%u preadd=%u ep=%llu devword=%llu\n", (int) gridDim.x,
               (int) gridDim.y, (int) blockIdx.x, (int) blockIdx.y, expected_blocks, *(volatile uint32_t*) head_arrive,
               (unsigned long long) ep, (unsigned long long) atomicAdd(reinterpret_cast<unsigned long long*>(&v85_epoch), 0ull));
    __threadfence_system();
    const uint32_t arrived = atomicAdd(head_arrive, 1u) + 1u;
    printf("v80 PUBLISH arrived=%u exp=%u ep=%llu epo=%p sig=%p READBACK sig_now=%llu epo_now=%llu\n", arrived, expected_blocks,
           (unsigned long long) ep, (void*) head_epoch, (void*) peer_head_sig,
           (unsigned long long) *reinterpret_cast<const volatile uint64_t*>(peer_head_sig),
           (unsigned long long) *reinterpret_cast<const volatile uint64_t*>(head_epoch));
    if (threadIdx.x == 0)
        printf("v92 GATE %s arrived=%u exp=%u\n", arrived == expected_blocks ? "HIT" : "MISS", arrived, expected_blocks);
    if (arrived == expected_blocks) {
        *head_arrive = 0u;
        (void) atomicExch(reinterpret_cast<unsigned long long*>(head_epoch), (unsigned long long) ep);   // v94: atomic lane
        (void) atomicAdd(reinterpret_cast<unsigned long long*>(&v85_epoch), 1ull);
        (void) atomicExch(reinterpret_cast<unsigned long long*>(peer_head_sig), (unsigned long long) ep);  // v94: was st_release_sys
        st_release_sys_u64(peer_head_sig, ep);
        if (threadIdx.x == 0)
            printf("v92 COMMITTED ep=%llu devword=%llu\n", (unsigned long long) ep,
                   (unsigned long long) atomicAdd(reinterpret_cast<unsigned long long*>(&v85_epoch), 0ull));
    }
}

// ---- full-logits push: rank 1's [T x r1] floats land in the peer's row at t * ld_dst, as float4s

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
push_logits_kernel(const float* __restrict__ local_y, float* __restrict__ peer_dst, int T, int r1_vec, int ld_vec,
                   uint64_t* head_epoch, uint64_t* peer_head_sig, uint32_t* head_arrive) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        printf("v88 PUSHLOG-ENTRY grid={%d,%d} epword=%llx EREAD=%llu\n", (int) gridDim.x, (int) gridDim.y,
               (unsigned long long) (uintptr_t) head_epoch,
               (unsigned long long) *reinterpret_cast<const volatile uint64_t*>(head_epoch));
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    const int total = T * r1_vec;
    const float4* src = reinterpret_cast<const float4*>(local_y);
    float4* dst = reinterpret_cast<float4*>(peer_dst);
    for (int idx = gtid; idx < total; idx += gstride) {
        const int t = idx / r1_vec;
        const int c = idx - t * r1_vec;
        st_wt_v4_f32(dst + (size_t) t * (size_t) ld_vec + c, src[idx]);
    }
    __syncthreads();
    if (tid == 0)
        publish_epoch((uint32_t) gridDim.x, atomicAdd(reinterpret_cast<unsigned long long*>(head_epoch), 0ull) + 1, head_arrive, head_epoch, peer_head_sig);   // v94
}

// Rank 0's side of a full-logits push: PDL-launched behind the head compute; thread 0 takes the epoch the push
// waits for and spins on the peer's signal.
__global__ void __launch_bounds__(32)
wait_logits_kernel(uint64_t* head_epoch, const uint64_t* head_sig, const uint32_t* abort_f, uint32_t* timeout_f) {
    if (threadIdx.x == 0)
        printf("v92 WAITLOG-ENTRY epword=%llx EREAD=%llu SIGREAD=%llu\n",
               (unsigned long long) (uintptr_t) head_epoch,
               (unsigned long long) *reinterpret_cast<const volatile uint64_t*>(head_epoch),
               (unsigned long long) *reinterpret_cast<const volatile uint64_t*>(head_sig));
    if (threadIdx.x == 0) {
        const uint64_t ep = atomicAdd(reinterpret_cast<unsigned long long*>(head_epoch), 1ull) + 1;   // v94: atomic bump
        (void) ep;
        spin_wait_sys(head_sig, ep, abort_f, timeout_f);
    }
    kernels::pdl_launch_dependents();
}

// ---- distributed push: rank 1, grid (kHeadSub, T), one block per (row, vocab slice)

__global__ void __launch_bounds__(kHeadBlk)
head_push_kernel(const float* __restrict__ local_y, float* __restrict__ peer_dst,
                 uint64_t* __restrict__ peer_topk_base, const int32_t* __restrict__ keep_d, int r0, int r1_vec,
                 int ld_vec, uint64_t* head_epoch, uint64_t* peer_head_sig, uint32_t* head_arrive) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
        printf("v88 PUSH-ENTRY grid={%d,%d} epword=%llx EREAD=%llu\n", (int) gridDim.x, (int) gridDim.y,
               (unsigned long long) (uintptr_t) head_epoch,
               (unsigned long long) *reinterpret_cast<const volatile uint64_t*>(head_epoch));
    if (blockIdx.x == 0 && threadIdx.x == 0)
        printf("v79 PUSH-RAN grid={%d,%d}\n", (int) gridDim.x, (int) gridDim.y);
    using Sort1 = cub::BlockMergeSort<uint64_t, kHeadBlk, 1>;
    using Sort2 = cub::BlockMergeSort<uint64_t, kHeadBlk, 2>;
    __shared__ uint64_t s_ep;
    __shared__ int s_keep;
    __shared__ uint64_t s_cut;
    __shared__ int s_ncand;
    __shared__ uint64_t s_cand[512];
    __shared__ union {
        typename Sort1::TempStorage sort1;
        typename Sort2::TempStorage sort2;
        uint64_t warp_red[8];
    } smem;

    const int sub = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        s_ep = atomicAdd(reinterpret_cast<unsigned long long*>(const_cast<uint64_t*>(head_epoch)), 0ull) + 1;   // v94
        s_keep = *keep_d;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int keep = s_keep;
    const int slot = (int) (ep & (uint64_t)(TpSync::kSlots - 1));
    // this block's slice of the row, in float4 units
    const int v_lo = (int) (((int64_t) sub * r1_vec) / TpSync::kHeadSub);
    const int v_hi = (int) (((int64_t) (sub + 1) * r1_vec) / TpSync::kHeadSub);
    const float4* src = reinterpret_cast<const float4*>(local_y) + (size_t) t * (size_t) r1_vec;
    constexpr size_t kSlotElems = (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK;
        constexpr size_t kSlotStride = kSlotElems + (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub;   // v97: + tag words
    uint64_t* peer_topk_slot = peer_topk_base + (size_t) slot * kSlotStride;
        uint64_t* peer_v97_tags = peer_topk_slot + kSlotElems;   // v97

    if (keep <= 0 || keep > TpSync::kHeadMaxK) {
        // no usable keep level: push the whole slice's floats (the full-logits path, slice by slice)
        float4* dst = reinterpret_cast<float4*>(peer_dst) + (size_t) t * (size_t) ld_vec;
        for (int i = v_lo + tid; i < v_hi; i += kHeadBlk) st_wt_v4_f32(dst + i, src[i]);
    } else if (keep == 1) {
        // greedy: the slice's single best (value, id) order key, one u64 per (row, slice)
        uint64_t best = 0ull;
        for (int i = v_lo + tid; i < v_hi; i += kHeadBlk) {
            const float4 v = src[i];
            const int base = r0 + (i << 2);
            const uint64_t k0 = tp_head_order_key(v.x, base);
            if (k0 > best) best = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1);
            if (k1 > best) best = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2);
            if (k2 > best) best = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3);
            if (k3 > best) best = k3;
        }
        best = warp_max_u64(best);
        if (lane == 0) smem.warp_red[warp] = best;
        __syncthreads();
        if (warp == 0) {
            uint64_t wv = lane < 8 ? smem.warp_red[lane] : 0ull;
            wv = warp_max_u64(wv);
            if (lane == 0) st_wt_u64(peer_topk_slot + (size_t) t * TpSync::kHeadSub + sub, wv);
        }
    } else {
        // exact top-`keep`: pass 1 finds each thread's best key and sorts the 256 thread maxima - the keep-th one
        // is a cut no top-keep element can fall below; pass 2 re-reads (L1-hot) only the slices at or above it.
        uint64_t tmax = 0ull;
        for (int i = v_lo + tid; i < v_hi; i += kHeadBlk) {
            const float4 v = src[i];
            const int base = r0 + (i << 2);
            const uint64_t k0 = tp_head_order_key(v.x, base);
            if (k0 > tmax) tmax = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1);
            if (k1 > tmax) tmax = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2);
            if (k2 > tmax) tmax = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3);
            if (k3 > tmax) tmax = k3;
        }
        uint64_t item1[1] = {tmax};
        Sort1(smem.sort1).Sort(item1, TpHeadKeyDesc{});
        if (tid == keep - 1) s_cut = item1[0];
        if (tid == 0) s_ncand = 0;
        __syncthreads();
        const uint64_t eff_cut = s_cut == 0ull ? 1ull : s_cut;   // every finite key beats 0; 0 means "all -inf"

        if (tmax >= eff_cut) {
            for (int i = v_lo + tid; i < v_hi; i += kHeadBlk) {
                const float4 v = src[i];
                const int base = r0 + (i << 2);
                const uint64_t ks[4] = {
                    tp_head_order_key(v.x, base),
                    tp_head_order_key(v.y, base + 1),
                    tp_head_order_key(v.z, base + 2),
                    tp_head_order_key(v.w, base + 3),
                };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (ks[j] >= eff_cut) {
                        const int pos = atomicAdd(&s_ncand, 1);
                        if (pos < 512) s_cand[pos] = ks[j];
                    }
                }
            }
        }
        __syncthreads();
        const int ncand = s_ncand;
        uint64_t* dst_k = peer_topk_slot + ((size_t) t * TpSync::kHeadSub + sub) * TpSync::kHeadMaxK;
        if (ncand <= 512) {
            // two candidates a thread, sorted block-wide: the first `keep` of the order are the slice's top-keep
            uint64_t items2[2];
            items2[0] = (2 * tid < ncand) ? s_cand[2 * tid] : 0ull;
            items2[1] = (2 * tid + 1 < ncand) ? s_cand[2 * tid + 1] : 0ull;
            __syncthreads();
            Sort2(smem.sort2).Sort(items2, TpHeadKeyDesc{});
            if (2 * tid < keep) st_wt_u64(dst_k + 2 * tid, items2[0]);
            if (2 * tid + 1 < keep) st_wt_u64(dst_k + 2 * tid + 1, items2[1]);
            if (sub == 0 && tid < 2) {   // v95: write-then-readback of the first candidates through the peer VA
                const uint64_t rb = ld_cg_u64(dst_k + tid);
                const uint64_t mine = (tid == 0) ? items2[0] : items2[1];
                printf("v95 PUSHK t=%d slot=%d w=%llx rb=%llx %s\n", t, slot, (unsigned long long) mine,
                       (unsigned long long) rb, mine == rb ? "OK" : "DIFF");
            }
        } else {
            // pathological (more than 512 candidates above the cut): exact iterative max-keep, one pass per rank
            uint64_t prev = 0xffffffffffffffffull;
            for (int r = 0; r < keep; ++r) {
                uint64_t best = 0ull;
                for (int i = v_lo + tid; i < v_hi; i += kHeadBlk) {
                    const float4 v = src[i];
                    const int base = r0 + (i << 2);
                    const uint64_t k0 = tp_head_order_key(v.x, base);
                    if (k0 < prev && k0 > best) best = k0;
                    const uint64_t k1 = tp_head_order_key(v.y, base + 1);
                    if (k1 < prev && k1 > best) best = k1;
                    const uint64_t k2 = tp_head_order_key(v.z, base + 2);
                    if (k2 < prev && k2 > best) best = k2;
                    const uint64_t k3 = tp_head_order_key(v.w, base + 3);
                    if (k3 < prev && k3 > best) best = k3;
                }
                best = warp_max_u64(best);
                if (lane == 0) smem.warp_red[warp] = best;
                __syncthreads();
                if (warp == 0) {
                    uint64_t wv = lane < 8 ? smem.warp_red[lane] : 0ull;
                    wv = warp_max_u64(wv);
                    if (lane == 0) {
                        s_cut = wv;
                        st_wt_u64(dst_k + r, wv);
                    }
                }
                __syncthreads();
                prev = s_cut;
            }
        }
    }

    __syncthreads();
    __syncthreads();   // v97b: this block's key stores complete before its tag is posted (system-fenced)
    if (tid == 0) {
        __threadfence_system();
        st_wt_u64(peer_v97_tags + (size_t) t * TpSync::kHeadSub + sub, ep);
        publish_epoch((uint32_t) (gridDim.x * gridDim.y), ep, head_arrive, head_epoch, peer_head_sig);
    }
}

// ---- merge: rank 0, grid (kHeadSub, T); records each row's argmax in m_out

__global__ void __launch_bounds__(kHeadBlk)
head_finish_kernel(float* __restrict__ head_logits, int32_t* __restrict__ m_out, const float* __restrict__ r1_rows,
                   const uint64_t* __restrict__ my_topk_base, uint64_t* __restrict__ head_r0_arg,
                   uint32_t* __restrict__ head_row_arr, const int32_t* __restrict__ keep_d, int r0, int n_vocab,
                   uint64_t* head_epoch, const uint64_t* head_sig, uint32_t* head_arrive,
                   const uint32_t* abort_f, uint32_t* timeout_f) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
        printf("v88 FIN-ENTRY grid={%d,%d} epword=%llx EREAD=%llu\n", (int) gridDim.x, (int) gridDim.y,
               (unsigned long long) (uintptr_t) head_epoch,
               (unsigned long long) *reinterpret_cast<const volatile uint64_t*>(head_epoch));
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
        printf("v79 FINISH-RAN grid={%d,%d} keep=%d\n", (int) gridDim.x, (int) gridDim.y, *keep_d);
    __shared__ uint64_t s_ep;
    __shared__ int s_keep;
    __shared__ int s_last_row;
    __shared__ uint64_t s_warp[8];

    const int sub = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        s_ep = atomicAdd(reinterpret_cast<unsigned long long*>(const_cast<uint64_t*>(head_epoch)), 0ull) + 1;   // v94
        s_keep = *keep_d;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int keep = s_keep;
    const int slot = (int) (ep & (uint64_t)(TpSync::kSlots - 1));
    constexpr size_t kSlotElems = (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK;
        constexpr size_t kSlotStride = kSlotElems + (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub;   // v97: + tag words
    const uint64_t* my_slot = my_topk_base + (size_t) slot * kSlotStride;
    const uint64_t* my_topk_slot = my_slot;
    const uint64_t* v97_tags = my_slot + kSlotElems;   // v97

    float* row = head_logits + (size_t) t * (size_t) n_vocab;
    const int r0_vec = r0 >> 2;
    const int r1_vec = (n_vocab - r0) >> 2;

    if (keep == 1) {
        // greedy: this slice's best key of rank 0's own columns; the row's last slice waits for the peer's key and
        // merges the 8 + 8 candidates into the row's argmax.
        const int v_lo = (int) (((int64_t) sub * r0_vec) / TpSync::kHeadSub);
        const int v_hi = (int) (((int64_t) (sub + 1) * r0_vec) / TpSync::kHeadSub);
        const float4* src = reinterpret_cast<const float4*>(row);
        uint64_t best = 0ull;
        for (int i = v_lo + tid; i < v_hi; i += kHeadBlk) {
            const float4 v = src[i];
            const int base = i << 2;
            const uint64_t k0 = tp_head_order_key(v.x, base);
            if (k0 > best) best = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1);
            if (k1 > best) best = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2);
            if (k2 > best) best = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3);
            if (k3 > best) best = k3;
        }
        best = warp_max_u64(best);
        if (lane == 0) s_warp[warp] = best;
        __syncthreads();
        if (warp == 0) {
            uint64_t wv = lane < 8 ? s_warp[lane] : 0ull;
            wv = warp_max_u64(wv);
            if (lane == 0) {
                head_r0_arg[(size_t) t * TpSync::kHeadSub + sub] = wv;
                __threadfence();
                s_last_row = (atomicAdd(&head_row_arr[t], 1u) + 1u == (uint32_t) TpSync::kHeadSub) ? 1 : 0;
            }
        }
        __syncthreads();
        if (s_last_row) {
            if (tid == 0) {
                head_row_arr[t] = 0u;
                spin_wait_sys(head_sig, ep, abort_f, timeout_f);   // v98: legacy gate for the merge path (tags only guard the pick)
            }
            __syncthreads();
            if (warp == 0) {
                uint64_t k = 0ull;
                if (tid == 0) v97_wait_tags(v97_tags, t, ep, abort_f, timeout_f, head_sig);   // v98
                __syncwarp();
                if (lane < TpSync::kHeadSub) {
                    k = ld_cg_u64(head_r0_arg + (size_t) t * TpSync::kHeadSub + lane);
                } else if (lane < 2 * TpSync::kHeadSub) {
                    k = ld_cg_u64(my_topk_slot + (size_t) t * TpSync::kHeadSub + (lane - TpSync::kHeadSub));
                }
                k = warp_max_u64(k);
                if (lane == 0) m_out[t] = (k != 0ull) ? tp_head_key_id(k) : 0;
            }
        }
    } else if (keep > 1 && keep <= TpSync::kHeadMaxK) {
        // top-k: the peer's candidates become exact where they land; the rest of the peer's columns stay -inf so
        // the sampler reads rank 0's exact part plus the peer's top-k.
        const int v_lo = (int) (((int64_t) sub * r1_vec) / TpSync::kHeadSub);
        const int v_hi = (int) (((int64_t) (sub + 1) * r1_vec) / TpSync::kHeadSub);
        float4* dst = reinterpret_cast<float4*>(row + r0);
        const float4 ninf = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        for (int i = v_lo + tid; i < v_hi; i += kHeadBlk) dst[i] = ninf;
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            s_last_row = (atomicAdd(&head_row_arr[t], 1u) + 1u == (uint32_t) TpSync::kHeadSub) ? 1 : 0;
        }
        __syncthreads();
        if (s_last_row) {
            if (tid == 0) {
                head_row_arr[t] = 0u;
                spin_wait_sys(head_sig, ep, abort_f, timeout_f);
            }
            __syncthreads();
            const int total = TpSync::kHeadSub * keep;
            for (int i = tid; i < total; i += kHeadBlk) {
                const int s = i / keep;
                const int j = i - s * keep;
                const uint64_t k = ld_cg_u64(my_topk_slot + ((size_t) t * TpSync::kHeadSub + s) * TpSync::kHeadMaxK + j);
                if (k != 0ull) row[tp_head_key_id(k)] = tp_head_key_val(k);
            }
        }
    } else {
        // full logits: scan rank 0's columns (overlapped with the peer's push), wait, then scan the peer's slice -
        // over P2P its rows are already in this row; over host memory the mapped rows are copied in as they are read.
        const int v0_lo = (int) (((int64_t) sub * r0_vec) / TpSync::kHeadSub);
        const int v0_hi = (int) (((int64_t) (sub + 1) * r0_vec) / TpSync::kHeadSub);
        const float4* src0 = reinterpret_cast<const float4*>(row);
        uint64_t best = 0ull;
        for (int i = v0_lo + tid; i < v0_hi; i += kHeadBlk) {
            const float4 v = src0[i];
            const int base = i << 2;
            const uint64_t k0 = tp_head_order_key(v.x, base);
            if (k0 > best) best = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1);
            if (k1 > best) best = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2);
            if (k2 > best) best = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3);
            if (k3 > best) best = k3;
        }
        if (tid == 0) spin_wait_sys(head_sig, ep, abort_f, timeout_f);
        __syncthreads();
        const int v1_lo = (int) (((int64_t) sub * r1_vec) / TpSync::kHeadSub);
        const int v1_hi = (int) (((int64_t) (sub + 1) * r1_vec) / TpSync::kHeadSub);
        float4* dst1 = reinterpret_cast<float4*>(row + r0);
        const float4* src1 = r1_rows != nullptr
                                 ? reinterpret_cast<const float4*>(r1_rows + (size_t) t * (size_t) (n_vocab - r0))
                                 : dst1;
        for (int i = v1_lo + tid; i < v1_hi; i += kHeadBlk) {
            const float4 v = ld_cg_v4_f32(src1 + i);
            if (r1_rows != nullptr) dst1[i] = v;
            const int base = r0 + (i << 2);
            const uint64_t k0 = tp_head_order_key(v.x, base);
            if (k0 > best) best = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1);
            if (k1 > best) best = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2);
            if (k2 > best) best = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3);
            if (k3 > best) best = k3;
        }
        best = warp_max_u64(best);
        if (lane == 0) s_warp[warp] = best;
        __syncthreads();
        if (warp == 0) {
            uint64_t wv = lane < 8 ? s_warp[lane] : 0ull;
            wv = warp_max_u64(wv);
            if (lane == 0) {
                head_r0_arg[(size_t) t * TpSync::kHeadSub + sub] = wv;
                __threadfence();
                s_last_row = (atomicAdd(&head_row_arr[t], 1u) + 1u == (uint32_t) TpSync::kHeadSub) ? 1 : 0;
            }
        }
        __syncthreads();
        if (s_last_row) {
            if (tid == 0) head_row_arr[t] = 0u;
            __syncthreads();
            if (warp == 0) {
                uint64_t k =
                    lane < TpSync::kHeadSub ? ld_cg_u64(head_r0_arg + (size_t) t * TpSync::kHeadSub + lane) : 0ull;
                k = warp_max_u64(k);
                if (lane == 0) m_out[t] = (k != 0ull) ? tp_head_key_id(k) : 0;
            }
        }
    }

    // the last block of the grid takes the epoch (no signal back: rank 0's push side does not exist)
    if (blockIdx.x == 0 && blockIdx.y == 0 && tid < 2) {   // v95: what the inbox answers at merge time
        const uint64_t k = ld_cg_u64(my_topk_slot + ((size_t) blockIdx.y * TpSync::kHeadSub + 0) * TpSync::kHeadMaxK + tid);
        printf("v95 FINISHK t=%d slot_ep=%llu k=%llx\n", (int) blockIdx.y, (unsigned long long) ep, (unsigned long long) k);
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t done = atomicAdd(head_arrive, 1u) + 1u;
        if (blockIdx.x == 0 && blockIdx.y == 0)
            printf("v80 FINISH-TAIL done=%u thresh=%u ep=%llu sig_now=%llu epo=%p\n", done,
                   (unsigned) (gridDim.x * gridDim.y), (unsigned long long) ep,
                   (unsigned long long) *reinterpret_cast<const volatile uint64_t*>(head_sig),
                   (void*) head_epoch);
        if (done == (uint32_t) (gridDim.x * gridDim.y)) {
            *head_arrive = 0u;
            *head_epoch = ep;
        }
    }
}

// ---- the drafter head's int8 plane gather and top-k list merge (the split head_topk's bind-time pieces)

__global__ void __launch_bounds__(kHeadBlk)
gather_i8_rows_kernel(const uint8_t* __restrict__ src_planes, const float* __restrict__ src_scales,
                      const int32_t* __restrict__ row_ids, int n_rows, int hidden_vec, uint8_t* __restrict__ dst_planes,
                      float* __restrict__ dst_scales) {
    const int r = (int) blockIdx.x;
    if (r >= n_rows) return;
    const int src_r = row_ids[r];
    if (threadIdx.x == 0) dst_scales[r] = src_r >= 0 ? src_scales[src_r] : 0.0f;
    const uint4* src =
        reinterpret_cast<const uint4*>(src_planes + (size_t) (src_r >= 0 ? src_r : 0) * ((size_t) hidden_vec << 4));
    uint4* dst = reinterpret_cast<uint4*>(dst_planes + (size_t) r * ((size_t) hidden_vec << 4));
    for (int i = (int) threadIdx.x; i < hidden_vec; i += kHeadBlk) {
        const uint4 v = src_r >= 0 ? src[i] : make_uint4(0u, 0u, 0u, 0u);
        st_wt_v4_u32(dst + i, v);
    }
}

// the drafter's row a column lands on: columns are dealt in blocks of `per` rows over `block`-row chunks
__device__ __forceinline__ int df2_row_of(int c, int block, int per) {
    return (c / per) * block + (block - per) + (c % per);
}

__global__ void __launch_bounds__(kHeadBlk)
dflash2_push_lp_kernel(const float* __restrict__ local_lp, const int32_t* __restrict__ row_ids,
                       float* __restrict__ peer_lp, int columns, int block, int per, int stride, int top_k,
                       uint64_t* head_epoch, uint64_t* peer_head_sig) {
    const int tid = (int) threadIdx.x;
    const int total = columns * top_k;
    for (int i = tid; i < total; i += kHeadBlk) {
        const int c = i / top_k;
        const int j = i - c * top_k;
        const int r = df2_row_of(c, block, per);
        const int off = r * stride + 2 + 2 * j;   // the pair list starts at float 2 of the row
        const int32_t local_id = __float_as_int(local_lp[off]);
        const float sc = local_lp[off + 1];
        const int32_t gid = local_id >= 0 ? row_ids[local_id] : -1;   // local -> global; absent stays absent
        const uint64_t pair = (uint64_t) (uint32_t) gid | ((uint64_t) __float_as_uint(sc) << 32);
        st_wt_u64(reinterpret_cast<uint64_t*>(peer_lp + off), pair);
    }
    __syncthreads();
    if (tid == 0) {   // single block: no arrival counter, the epoch bump is the signal
        __threadfence_system();
        const uint64_t ep = *head_epoch + 1;
        *head_epoch = ep;
        st_release_sys_u64(peer_head_sig, ep);
    }
}

__global__ void __launch_bounds__(kHeadBlk)
dflash2_merge_lp_kernel(float* __restrict__ lp, const float* __restrict__ r1_lp, int columns, int block, int per,
                        int stride, int top_k, uint64_t* head_epoch, const uint64_t* head_sig,
                        const uint32_t* abort_f, uint32_t* timeout_f) {
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        const uint64_t ep = *head_epoch + 1;
        *head_epoch = ep;
        spin_wait_sys(head_sig, ep, abort_f, timeout_f);
    }
    __syncthreads();
    for (int c = tid; c < columns; c += kHeadBlk) {
        const int r = df2_row_of(c, block, per);
        float* a = lp + (size_t) r * stride + 2;
        const uint64_t* b = reinterpret_cast<const uint64_t*>(r1_lp + (size_t) r * stride + 2);
        int32_t aid[16], bid[16], oid[16];
        float asc[16], bsc[16], osc[16];
        for (int j = 0; j < top_k; ++j) {
            aid[j] = __float_as_int(a[2 * j]);
            asc[j] = a[2 * j + 1];
            const uint64_t p = ld_cg_u64(b + j);
            bid[j] = (int32_t) (uint32_t) p;
            bsc[j] = __uint_as_float((uint32_t) (p >> 32));
        }
        // two sorted lists in: higher score wins, equal scores take the lower global id, absent (-1) ids drop out
        int ia = 0, ib = 0;
        for (int j = 0; j < top_k; ++j) {
            const bool va = ia < top_k && aid[ia] >= 0;
            const bool vb = ib < top_k && bid[ib] >= 0;
            bool take_a = true;
            if (!va && !vb) {
                oid[j] = -1;
                osc[j] = 0.0f;
                continue;
            } else if (!va) {
                take_a = false;
            } else if (!vb) {
                take_a = true;
            } else {
                take_a = (asc[ia] > bsc[ib]) || (asc[ia] == bsc[ib] && aid[ia] < bid[ib]);
            }
            if (take_a) {
                oid[j] = aid[ia];
                osc[j] = asc[ia];
                ++ia;
            } else {
                oid[j] = bid[ib];
                osc[j] = bsc[ib];
                ++ib;
            }
        }
        for (int j = 0; j < top_k; ++j) {
            a[2 * j] = __int_as_float(oid[j]);
            a[2 * j + 1] = osc[j];
        }
    }
}

}  // namespace

// v85 DIAG: seed the head epoch word from a KERNEL (atomic path) once per process.
namespace { __global__ void v85_seed_kernel(uint64_t* word) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const unsigned long long prev = atomicExch(reinterpret_cast<unsigned long long*>(word), 200ull);
        printf("v85 SEED-KERNEL wrote 200 prev=%llu now=%llu\n", prev,
               (unsigned long long) atomicAdd(reinterpret_cast<unsigned long long*>(word), 0ull));
    }
} }  // namespace
void tp_v85_seed(uint64_t* word) {
    static bool done85 = false;
    if (done85 || word == nullptr) return;
    done85 = true;
    v85_seed_kernel<<<1, 32>>>(word);
    (void) cudaDeviceSynchronize();
}

// v78 DIAG: identity for the capture-time graph walk of the head handshake nodes.
bool tp_head_is_finish_kernel(const void* f) { return f == reinterpret_cast<const void*>(&head_finish_kernel); }
bool tp_head_is_push_kernel(const void* f) { return f == reinterpret_cast<const void*>(&head_push_kernel); }

void tp_push_logits_f32(const float* local_y, float* peer_logits_dst, int T, int r1, int ld_dst,
                        const TpSync& sync, void* stream) {
    if (T <= 0 || r1 <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    push_logits_kernel<256><<<16, 256, 0, cs>>>(local_y, peer_logits_dst, T, r1 >> 2, ld_dst >> 2, sync.logit_epoch,
                                                sync.peer_logit_sig, sync.logit_arrive);   // v93 own words
}

void tp_wait_logits(const TpSync& sync, void* stream) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    kernels::launch_pdl(wait_logits_kernel, dim3(1), dim3(32), 0, cs, sync.logit_epoch, sync.logit_sig, sync.h_abort,
                        sync.h_timeout);   // v93 own words
}

void tp_head_push(const float* local_y, float* peer_logits_dst, const int32_t* keep_d, int T, int r0, int r1,
                  int ld_dst, const TpSync& sync, void* stream) {
    if (T <= 0 || r1 <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    head_push_kernel<<<dim3(TpSync::kHeadSub, (unsigned) T), kHeadBlk, 0, cs>>>(
        local_y, peer_logits_dst, sync.peer_head_topk, keep_d, r0, r1 >> 2, ld_dst >> 2, sync.head_epoch,
        sync.peer_head_sig, sync.head_arrive);
}

void tp_head_finish(float* head_logits, int32_t* m_out, const float* r1_rows, const int32_t* keep_d, int T, int r0,
                    int n_vocab, const TpSync& sync, void* stream) {
    if (T <= 0 || n_vocab <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    head_finish_kernel<<<dim3(TpSync::kHeadSub, (unsigned) T), kHeadBlk, 0, cs>>>(
        head_logits, m_out, r1_rows, sync.my_head_topk, sync.head_r0_arg, sync.head_row_arr, keep_d, r0, n_vocab,
        sync.head_epoch, sync.head_sig, sync.head_arrive, sync.h_abort, sync.h_timeout);
}

void tp_gather_i8_rows(const uint8_t* src_planes, const float* src_scales, const int32_t* row_ids, int n_rows,
                       int hidden, uint8_t* dst_planes, float* dst_scales, void* stream) {
    if (n_rows <= 0 || hidden <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    gather_i8_rows_kernel<<<(unsigned) n_rows, kHeadBlk, 0, cs>>>(src_planes, src_scales, row_ids, n_rows,
                                                                  hidden >> 4, dst_planes, dst_scales);
}

void tp_dflash2_push_lp(const float* local_lp, const int32_t* row_ids, float* peer_lp, int columns, int block,
                        int per, int stride, int top_k, const TpSync& sync, void* stream) {
    if (columns <= 0 || top_k <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    dflash2_push_lp_kernel<<<1, kHeadBlk, 0, cs>>>(local_lp, row_ids, peer_lp, columns, block, per, stride, top_k,
                                                   sync.head_epoch, sync.peer_head_sig);
}

void tp_dflash2_merge_lp(float* lp, const float* r1_lp, int columns, int block, int per, int stride, int top_k,
                         const TpSync& sync, void* stream) {
    if (columns <= 0 || top_k <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    dflash2_merge_lp_kernel<<<1, kHeadBlk, 0, cs>>>(lp, r1_lp, columns, block, per, stride, top_k, sync.head_epoch,
                                                    sync.head_sig, sync.h_abort, sync.h_timeout);
}

}  // namespace basalt::model