// src/kernels/cuda/tp_link.cu - the two-GPU tensor-parallel link: the pair's sync buffers over P2P or host memory
// and the FP32 all-reduce (include/basalt/model/tp_link.hpp).
//
// The mapped-host coherence law of the rig applies to every cross-card transfer (architecture/multi-gpu.md and the
// TP pitfalls): a plain store to mapped memory leaves the data dirty in the writer's L2 and a fence does not evict
// it - publish with st.global.wt, consume with ld.global.cg; a gpu-scope relay does not order a block's reads of a
// host-memory inbox, so every block acquires the peer's flag at system scope itself before reading it.
#include <unistd.h>
#include "basalt/model/tp_link.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "tp_sync.cuh"

namespace basalt::model {
namespace {

// The flag/store/load helpers live in tp_sync.cuh, shared with tp_head.cu.
using namespace tp_detail;

// Single-block PUSH FP32 all-reduce: a decode-sized payload stays in registers between the push and the sum (up to
// 8 float4 per thread; more than the inbox holds never reaches this kernel).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_1blk(const float* __restrict__ in_local, float* __restrict__ out, float* __restrict__ my_recv,
                  float* __restrict__ peer_recv, uint64_t n_elems, uint64_t stride, int rank, uint64_t* my_epoch,
                  uint64_t* my_sig, uint64_t* peer_sig, const uint32_t* abort_f, uint32_t* timeout_f) {
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    kernels::pdl_wait();
    if (tid == 0) {
        const uint64_t ep = *my_epoch + 1;
        *my_epoch = ep;
        s_ep = ep;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int)(ep & (uint64_t)(TpSync::kSlots - 1));
    const float4* const in_v = reinterpret_cast<const float4*>(in_local);
    float4* const peer_v = reinterpret_cast<float4*>(peer_recv + (size_t) slot * stride);
    const float4* const my_v = reinterpret_cast<const float4*>(my_recv + (size_t) slot * stride);
    float4* const out_v = reinterpret_cast<float4*>(out);
    const int n_vec = (int)(n_elems >> 2);

    float4 reg[8];
    int r_idx = 0;
    for (int i = tid; i < n_vec; i += kThreads) {
        const float4 v = in_v[i];
        if (r_idx < 8) reg[r_idx++] = v;
        st_wt_v4_f32(peer_v + i, v);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        spin_wait_sys(my_sig, ep, abort_f, timeout_f);
    }
    __syncthreads();
    kernels::pdl_launch_dependents();

    r_idx = 0;
    for (int i = tid; i < n_vec; i += kThreads) {
        const float4 a = (r_idx < 8) ? reg[r_idx++] : in_v[i];
        const float4 b = ld_cg_v4_f32(my_v + i);
        float4 r;
        // rank 0's partial plus rank 1's on both ranks: IEEE addition commutes exactly, so both ranks hold the
        // same bits (the rank-swap law; the spelled-out order documents it)
        r.x = rank == 0 ? a.x + b.x : b.x + a.x;
        r.y = rank == 0 ? a.y + b.y : b.y + a.y;
        r.z = rank == 0 ? a.z + b.z : b.z + a.z;
        r.w = rank == 0 ? a.w + b.w : b.w + a.w;
        out_v[i] = r;
    }
}

// Multi-block PUSH FP32 all-reduce for larger payloads: the last block to arrive signals the peer and waits for
// its flag, then broadcasts a gpu-scope local_ready; every other block waits on local_ready and then acquires the
// peer's flag at system scope itself before it reads the (possibly host-memory) inbox.
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_multi(const float* __restrict__ in_local, float* __restrict__ out, float* __restrict__ my_recv,
                   float* __restrict__ peer_recv, uint64_t n_elems, uint64_t stride, int rank, uint64_t* my_epoch,
                   uint64_t* my_sig, uint64_t* peer_sig, uint32_t* arrive_cnt, uint64_t* local_ready,
                   const uint32_t* abort_f, uint32_t* timeout_f) {
    kernels::pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    if (tid == 0) s_ep = *reinterpret_cast<const volatile uint64_t*>(my_epoch) + 1;
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int)(ep & (uint64_t)(TpSync::kSlots - 1));
    const float4* const in_v = reinterpret_cast<const float4*>(in_local);
    float4* const peer_v = reinterpret_cast<float4*>(peer_recv + (size_t) slot * stride);
    const float4* const my_v = reinterpret_cast<const float4*>(my_recv + (size_t) slot * stride);
    float4* const out_v = reinterpret_cast<float4*>(out);
    const int n_vec = (int)(n_elems >> 2);

    for (int i = gtid; i < n_vec; i += gstride) st_wt_v4_f32(peer_v + i, in_v[i]);
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t arrived = atomicAdd(arrive_cnt, 1u) + 1u;
        if (arrived == (uint32_t) gridDim.x) {
            *arrive_cnt = 0u;
            *my_epoch = ep;
            st_release_sys_u64(peer_sig, ep);
            spin_wait_sys(my_sig, ep, abort_f, timeout_f);
            st_release_gpu_u64(local_ready, ep);
        } else {
            spin_wait_gpu(local_ready, ep, abort_f, timeout_f);
            // every block acquires the peer's flag at system scope itself before it reads the inbox: a gpu-scope
            // relay through local_ready does not order this block's reads of a host-memory inbox
            (void) ld_acquire_sys_u64(my_sig);
        }
    }
    __syncthreads();
    kernels::pdl_launch_dependents();

    for (int i = gtid; i < n_vec; i += gstride) {
        const float4 a = in_v[i];
        const float4 b = ld_cg_v4_f32(my_v + i);
        float4 r;
        r.x = rank == 0 ? a.x + b.x : b.x + a.x;
        r.y = rank == 0 ? a.y + b.y : b.y + a.y;
        r.z = rank == 0 ? a.z + b.z : b.z + a.z;
        r.w = rank == 0 ? a.w + b.w : b.w + a.w;
        out_v[i] = r;
    }
}

constexpr int kThreads1Blk = 512;   // 8 float4 a thread: up to 16384 FP32 in registers
constexpr int kThreadsMulti = 256;
constexpr int kMaxBlocks = 32;

}  // namespace

bool tp_link_choose(int dev0, int dev1, const std::string& force, TpLink& link, std::string& err) {
    int c01 = 0, c10 = 0;
    if (cudaDeviceCanAccessPeer(&c01, dev0, dev1) != cudaSuccess) c01 = 0;
    if (cudaDeviceCanAccessPeer(&c10, dev1, dev0) != cudaSuccess) c10 = 0;
    (void) cudaGetLastError();
    const bool p2p = c01 && c10;
    if (force == "host") {
        link = TpLink::Host;
    } else if (force == "p2p") {
        if (!p2p) {
            err = "--diag-tensor-link p2p: CUDA reports no peer access both ways between GPU " + std::to_string(dev0) +
                  " and GPU " + std::to_string(dev1) + " (" + std::to_string(c01) + "/" + std::to_string(c10) + ")";
            return false;
        }
        link = TpLink::P2P;
    } else {
        link = p2p ? TpLink::P2P : TpLink::Host;
    }
    return true;
}

const char* tp_link_name(TpLink link) { return link == TpLink::P2P ? "P2P" : "host memory"; }

// The sliced all-reduce's three host rendezvous per epoch: `sent` (each rank recorded its sl_used_ev of the epoch
// before, so its receive areas are free), `posted` (each rank recorded this epoch's sl_sent_ev) and `summed` (each
// rank queued this epoch's sums).  Shared by the pair; one cell per rank.
struct TpDmaBarrier {
    std::atomic<uint64_t> sent[2] = {0, 0};
    std::atomic<uint64_t> posted[2] = {0, 0};
    std::atomic<uint64_t> summed[2] = {0, 0};
};

// Both ranks' host threads at epoch `ep` of `flag`; false when the sync was aborted (the pair failed; the run does).
bool rendezvous(std::atomic<uint64_t>* flag, int rank, uint64_t ep, const uint32_t* h_abort) {
    flag[rank].store(ep, std::memory_order_release);
    while (flag[1 - rank].load(std::memory_order_acquire) < ep) {
        if (h_abort != nullptr && *(reinterpret_cast<const volatile uint32_t*>(h_abort)) != 0u) return false;
        std::this_thread::yield();
    }
    return true;
}

// The pair's buffers. Both links: the abort and timeout words and the signals in one mapped pinned host region
// (256 B cells, no false sharing), each rank's counters (my_epoch, arrive_cnt, local_ready) in its own VRAM. The
// mailboxes a rank's peer writes (my_sig, my_recv_f32): with P2P in the rank's own VRAM, the peer writing through
// peer access; with host memory in the region above the flag cells. Every pair carries the head's epoch/signal pair
// (head_epoch, head_sig, peer_head_sig, head_arrive): the verifier's LM head and the DFlash2 drafter's top-k lists
// hand off over it.  A pair with an inbox of 65536 floats or more (the verifier's) additionally carries rank 0's
// top-k inbox and the head scratch (head_r0_arg, head_row_arr on both ranks / rank 0).  A pair allocated
// with sliced_elems > 0 (the prompt pair) instead carries the sliced all-reduce: the FP32 and BF16 receive areas
// (in the region under host memory, in VRAM under P2P), a VRAM staging copy of this rank's columns for the sums
// (host memory only: a kernel reading the region over PCIe would hold its SMs for the link's latency, a copy
// engine holds none), the copy/sum/all-gather streams and the per-slice events, and the pair's rendezvous.
bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, uint64_t max_f32_elems, int64_t sliced_elems, TpLink link,
                   std::string& err) {
    pair[0] = TpSync{};
    pair[1] = TpSync{};
    if (dev0 < 0 || dev1 < 0 || dev0 == dev1) {
        err = "tp_sync_alloc: requires two distinct CUDA devices";
        return false;
    }
    if (max_f32_elems == 0) {
        err = "tp_sync_alloc: needs an inbox capacity";
        return false;
    }
    const bool host = link == TpLink::Host;
    const bool prompt = sliced_elems > 0;
    const bool head = !prompt && max_f32_elems >= 65536;
    auto up = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const size_t cell = 256;   // [abort][timeout][sig0][sig1][hsig0][hsig1], one 256 B cell each
    const size_t words = 6 * cell;
    const size_t inbox = up((size_t) TpSync::kSlots * max_f32_elems * sizeof(float));
    const size_t topk = head
                              ? up((size_t) TpSync::kSlots * TpSync::kHeadMaxT * TpSync::kHeadSub *
                                       (TpSync::kHeadMaxK + 1) * sizeof(uint64_t))   // v97b: +1 u64 per (t,sub) tag
                              : 0;
    const size_t sl_bytes = prompt ? up((size_t) sliced_elems * sizeof(float)) : 0;
    const size_t ag_bytes = prompt ? up((size_t) sliced_elems * sizeof(uint16_t)) : 0;
    // region: [flags][inbox 0][inbox 1][rank 0's top-k][slice 0][slice 1][gather 0][gather 1]
    const size_t total = words + (host ? 2 * inbox + topk + 2 * sl_bytes + 2 * ag_bytes : 0);
    uint8_t* h = nullptr;
    {
        const core::OnDevice on(dev0);
        if (cudaHostAlloc((void**) &h, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tp_sync_alloc: cannot pin " + std::to_string(total >> 20) + " MiB of host memory for the link";
            return false;
        }
    }
    std::memset(h, 0, total);
    uint8_t* const f32_h[2] = {h + words, h + words + inbox};
    uint8_t* const topk_h = h + words + 2 * inbox;
    uint8_t* const sl_h[2] = {topk_h + topk, topk_h + topk + sl_bytes};
    uint8_t* const ag_h[2] = {sl_h[1] + sl_bytes, sl_h[1] + sl_bytes + ag_bytes};
    bool ok = true;
    for (int r = 0; r < 2 && ok; ++r) {
        const int dev = r == 0 ? dev0 : dev1;
        TpSync& s = pair[r];
        s.dev = dev;
        s.peer_dev = r == 0 ? dev1 : dev0;
        s.rank = r;
        s.link = link;
        s.max_f32_elems = max_f32_elems;
        s.sl_elems = sliced_elems;
        s.h_region = h;
        s.h_abort = reinterpret_cast<uint32_t*>(h);
        s.h_timeout = reinterpret_cast<uint32_t*>(h + cell);
        if (host) {
            s.my_sig = reinterpret_cast<uint64_t*>(h + 2 * cell + (size_t) r * cell);
            s.my_recv_f32 = reinterpret_cast<float*>(f32_h[r]);
            if (prompt) {
                s.my_recv_sl = reinterpret_cast<float*>(sl_h[r]);
                s.my_recv_ag = reinterpret_cast<uint16_t*>(ag_h[r]);
            }
            s.head_sig = reinterpret_cast<uint64_t*>(h + 4 * cell + (size_t) r * cell);   // every pair's head signal
            if (head && r == 0) s.my_head_topk = reinterpret_cast<uint64_t*>(topk_h);
        }
        {
            const core::OnDevice on(dev);
            uint64_t* ep = nullptr;
            uint32_t* ac = nullptr;
            uint64_t* lr = nullptr;
            uint64_t* sig = nullptr;
            float* recv = nullptr;
            uint64_t* hsig = nullptr;
            uint64_t* hep = nullptr;
            uint64_t* lep = nullptr; uint32_t* larr = nullptr; uint64_t* lsig = nullptr;   // v93
            uint32_t* har = nullptr;
            uint64_t* topk_d = nullptr;
            uint64_t* r0arg = nullptr;
            uint32_t* rrow = nullptr;
            float* recv_sl = nullptr;
            uint16_t* recv_ag = nullptr;
            float* stage = nullptr;
            const size_t r0_bytes = (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub * sizeof(uint64_t);
            const size_t rrow_bytes = (size_t) TpSync::kHeadMaxT * sizeof(uint32_t);
            ok = cudaMalloc((void**) &ep, 8) == cudaSuccess && cudaMalloc((void**) &ac, 4) == cudaSuccess &&
                 cudaMalloc((void**) &lr, 8) == cudaSuccess && cudaMemset(ep, 0, 8) == cudaSuccess &&
                 cudaMemset(ac, 0, 4) == cudaSuccess && cudaMemset(lr, 0, 8) == cudaSuccess;
            // v91 FIX: the old chain ended with `&& (!host && ...)`, which made host mode ALWAYS fail the alloc.
            if (ok && !host)
                ok = cudaMalloc((void**) &sig, 8) == cudaSuccess && cudaMemset(sig, 0, 8) == cudaSuccess &&
                     cudaHostAlloc((void**) &lsig, 8, cudaHostAllocMapped) == cudaSuccess &&
                     cudaMemset(lsig, 0, 8) == cudaSuccess &&
                     cudaHostAlloc((void**) &hsig, 8, cudaHostAllocMapped) == cudaSuccess &&
                     cudaMemset(hsig, 0, 8) == cudaSuccess &&
                     cudaMalloc((void**) &recv, (size_t) TpSync::kSlots * max_f32_elems * sizeof(float)) ==
                         cudaSuccess;
            if (ok && prompt && !host)   // the staging copy: VRAM under both links, the sums read it, not the region
                ok = cudaMalloc((void**) &stage, (size_t) (sliced_elems / 2) * sizeof(float)) == cudaSuccess;
            if (ok && prompt && !host)
                ok = cudaMalloc((void**) &recv_sl, sl_bytes) == cudaSuccess &&
                     cudaMalloc((void**) &recv_ag, ag_bytes) == cudaSuccess;
            if (prompt) {   // the sliced all-reduce's streams and events
                cudaStream_t cs = nullptr, ss = nullptr, as = nullptr;
                cudaEvent_t used = nullptr;
                cudaEvent_t in_ev[TpSync::kMaxSlices] = {}, sent_ev[TpSync::kMaxSlices] = {},
                            sum_ev[TpSync::kMaxSlices] = {}, ag_ev[TpSync::kMaxSlices] = {};
                ok = cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess &&
                     cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking) == cudaSuccess &&
                     cudaStreamCreateWithFlags(&as, cudaStreamNonBlocking) == cudaSuccess &&
                     cudaEventCreateWithFlags(&used, cudaEventDisableTiming) == cudaSuccess;
                for (int i = 0; ok && i < TpSync::kMaxSlices; ++i)
                    ok = cudaEventCreateWithFlags(&in_ev[i], cudaEventDisableTiming) == cudaSuccess &&
                         cudaEventCreateWithFlags(&sent_ev[i], cudaEventDisableTiming) == cudaSuccess &&
                         cudaEventCreateWithFlags(&sum_ev[i], cudaEventDisableTiming) == cudaSuccess &&
                         cudaEventCreateWithFlags(&ag_ev[i], cudaEventDisableTiming) == cudaSuccess;
                if (ok) {
                    s.sl_copy = cs;
                    s.sl_sum = ss;
                    s.sl_ag = as;
                    s.sl_used_ev = used;
                    for (int i = 0; i < TpSync::kMaxSlices; ++i) {
                        s.sl_in_ev[i] = in_ev[i];
                        s.sl_sent_ev[i] = sent_ev[i];
                        s.sl_sum_ev[i] = sum_ev[i];
                        s.sl_ag_ev[i] = ag_ev[i];
                    }
                }
            }
            // the head's epoch pair on every rank (the verifier's LM head and the drafter's top-k lists both use it)
            ok = ok && cudaHostAlloc((void**) &hep, 8, cudaHostAllocMapped) == cudaSuccess &&
                 cudaHostAlloc((void**) &har, 4, cudaHostAllocMapped) == cudaSuccess &&
                 cudaMemset(hep, 0, 8) == cudaSuccess && cudaMemset(har, 0, 4) == cudaSuccess &&
                 cudaHostAlloc((void**) &lep, 8, cudaHostAllocMapped) == cudaSuccess &&
                 cudaHostAlloc((void**) &larr, 4, cudaHostAllocMapped) == cudaSuccess &&
                 cudaMemset(lep, 0, 8) == cudaSuccess && cudaMemset(larr, 0, 4) == cudaSuccess;   // v93   // v86: pinned class
            if (ok && head) {   // rank 0's top-k inbox and the pair's head scratch
                if (ok && !host && r == 0)
                    ok = cudaHostAlloc((void**) &topk_d, topk, cudaHostAllocMapped) == cudaSuccess && cudaMemset(topk_d, 0, topk) == cudaSuccess;
                if (ok && r == 0)
                    ok = cudaHostAlloc((void**) &r0arg, r0_bytes, cudaHostAllocMapped) == cudaSuccess &&
                         cudaHostAlloc((void**) &rrow, rrow_bytes, cudaHostAllocMapped) == cudaSuccess &&
                         cudaMemset(r0arg, 0, r0_bytes) == cudaSuccess && cudaMemset(rrow, 0, rrow_bytes) ==
                             cudaSuccess;
            }
            if (!ok) {
                (void) cudaGetLastError();
                err = "tp_sync_alloc: cannot allocate the sync buffers on CUDA" + std::to_string(dev);
                tp_sync_free(pair);   // frees what got allocated, the region included
                return false;
            }
            s.my_epoch = ep;
            s.arrive_cnt = ac;
            s.local_ready = lr;
            s.sl_stage = stage;
            if (prompt) {
                s.my_recv_sl = host ? s.my_recv_sl : recv_sl;
                s.my_recv_ag = host ? s.my_recv_ag : recv_ag;
            }
            s.head_epoch = hep;
            s.logit_epoch = lep; s.logit_arrive = larr;   // v93
            s.head_arrive = har;
            if (head && r == 0) {
                s.head_r0_arg = r0arg;
                s.head_row_arr = rrow;
            }
            if (!host) {
                s.my_sig = sig;
                s.my_recv_f32 = recv;
                s.head_sig = hsig; s.logit_sig = lsig;   // v94: peer_logit_sig crossed uniformly below
                if (head && r == 0) s.my_head_topk = topk_d;
            }
        }
    }
    if (!ok) return false;
    TpDmaBarrier* bar = prompt ? new TpDmaBarrier() : nullptr;
    for (int r = 0; r < 2; ++r) {
        pair[r].peer_sig = pair[1 - r].my_sig;
        pair[r].peer_recv_f32 = pair[1 - r].my_recv_f32;
        pair[r].peer_recv_sl = pair[1 - r].my_recv_sl;
        pair[r].peer_recv_ag = pair[1 - r].my_recv_ag;
        pair[r].peer_sl_used_ev = pair[1 - r].sl_used_ev;
        pair[r].dma_bar = bar;
        for (int i = 0; i < TpSync::kMaxSlices; ++i) {
            pair[r].peer_sl_sent_ev[i] = pair[1 - r].sl_sent_ev[i];
            pair[r].peer_sl_sum_ev[i] = pair[1 - r].sl_sum_ev[i];
        }
        pair[r].peer_head_sig = pair[1 - r].head_sig;
        pair[r].peer_logit_sig = pair[1 - r].logit_sig;   // v93
        if (head) pair[r].peer_head_topk = pair[0].my_head_topk;   // rank 0 reads its own inbox; rank 1 pushes into it
    }
    {   // v82 DIAG: memory-identity self-test. Seed small magics into the two head words from the
        // HOST, read back from the HOST; the window-time PUBLISH/FINISH readbacks then show whether
        // the kernels see the host's writes and whether a kernel store replaces the magic for good.
        const uint64_t mag0 = 100ull, mag1 = 200ull;
        for (int r = 0; r < 2; ++r) {
            if (pair[r].dev < 0) continue;
            const core::OnDevice on(pair[r].dev);
            const uint64_t m = r == 0 ? mag0 : mag1;
            uint64_t bs = 0xffffull, be = 0xffffull, ws = 0, we = 0;
            (void) cudaMemcpy(pair[r].head_sig, &m, sizeof(m), cudaMemcpyHostToDevice);
            (void) cudaMemcpy(pair[r].head_epoch, &m, sizeof(m), cudaMemcpyHostToDevice);
            (void) cudaMemcpy(&bs, pair[r].head_sig, sizeof(bs), cudaMemcpyDeviceToHost);
            (void) cudaMemcpy(&be, pair[r].head_epoch, sizeof(be), cudaMemcpyDeviceToHost);
            (void) cudaMemcpy(&ws, pair[r].head_sig, sizeof(ws), cudaMemcpyDeviceToHost);   // second read
            (void) cudaMemcpy(&we, pair[r].head_epoch, sizeof(we), cudaMemcpyDeviceToHost);
            std::fprintf(stderr, "v87 SELFTEST rank=%d dev=%d pid=%d sig(wrote=%llu read=%llu,%llu) epoch(wrote=%llu read=%llu,%llu) sp=%p ep=%p\n",
                         r, (int) pair[r].dev, (int) getpid(), (unsigned long long) m, (unsigned long long) bs,
                         (unsigned long long) ws, (unsigned long long) m, (unsigned long long) be,
                         (unsigned long long) we, (void*) pair[r].head_sig, (void*) pair[r].head_epoch);
            std::fflush(stderr);
        }
    }
    return true;
}

void tp_sync_free(TpSync pair[2]) {
    if (pair[0].h_region) {   // abort first: no kernel of the pair may still be spinning
        *(volatile uint32_t*) pair[0].h_region = 1u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    for (int r = 0; r < 2; ++r) {
        TpSync& s = pair[r];
        if (s.dev < 0) continue;
        {
            const core::OnDevice on(s.dev);
            (void) cudaDeviceSynchronize();
            if (s.sl_copy) cudaStreamDestroy((cudaStream_t) s.sl_copy);
            if (s.sl_sum) cudaStreamDestroy((cudaStream_t) s.sl_sum);
            if (s.sl_ag) cudaStreamDestroy((cudaStream_t) s.sl_ag);
            if (s.sl_used_ev) cudaEventDestroy((cudaEvent_t) s.sl_used_ev);
            for (int i = 0; i < TpSync::kMaxSlices; ++i)
                for (void* ev : {s.sl_in_ev[i], s.sl_sent_ev[i], s.sl_sum_ev[i], s.sl_ag_ev[i]})
                    if (ev) cudaEventDestroy((cudaEvent_t) ev);
            if (s.my_epoch) cudaFree(s.my_epoch);
            if (s.arrive_cnt) cudaFree(s.arrive_cnt);
            if (s.local_ready) cudaFree(s.local_ready);
            if (s.sl_stage) cudaFree(s.sl_stage);   // VRAM under both links
            if (s.link == TpLink::P2P) {   // with host memory these live in the region
                if (s.my_sig) cudaFree(s.my_sig);
                if (s.my_recv_f32) cudaFree(s.my_recv_f32);
                if (s.my_recv_sl) cudaFree(s.my_recv_sl);
                if (s.my_recv_ag) cudaFree(s.my_recv_ag);
            }
            if (s.head_epoch) cudaFree(s.head_epoch);
            if (s.head_arrive) cudaFree(s.head_arrive);
            if (s.head_r0_arg) cudaFree(s.head_r0_arg);
            if (s.head_row_arr) cudaFree(s.head_row_arr);
            if (s.link == TpLink::P2P && s.head_sig) cudaFree(s.head_sig);
            if (s.link == TpLink::P2P && s.my_head_topk) cudaFree(s.my_head_topk);
        }
    }
    if (pair[0].dma_bar) delete (TpDmaBarrier*) pair[0].dma_bar;
    if (pair[0].h_region) {
        cudaFreeHost(pair[0].h_region);
        pair[0].h_region = nullptr;
        pair[1].h_region = nullptr;
    }
    pair[0] = TpSync{};
    pair[1] = TpSync{};
}

void tp_sync_abort(const TpSync& sync) {
    if (sync.h_abort) {
        *(volatile uint32_t*) sync.h_abort = 1u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

bool tp_sync_timed_out(const TpSync& sync) {
    return sync.h_timeout != nullptr && *(volatile const uint32_t*) sync.h_timeout != 0u;
}

// After a failed window: raise the abort word (so no wait of the pair still spins), wait for both cards to finish,
// then zero the counters, flags and epochs. The watchdog threads may outlive this call on the failure path (a card
// that does not finish ends the engine), so their state is deliberately leaked.
struct RecoverState {
    std::atomic<bool> done0{false};
    std::atomic<bool> done1{false};
    std::atomic<bool> failed{false};
};

bool tp_sync_recover(TpSync pair[2], int wait_ms, std::string& err) {
    if (!pair[0].valid() && !pair[1].valid()) return true;   // nothing was allocated: nothing to do
    tp_sync_abort(pair[0]);
    auto* st = new RecoverState();
    for (int r = 0; r < 2; ++r) {
        const int dev = pair[r].dev;
        std::thread([st, dev, r] {
            const core::OnDevice on(dev);
            if (cudaDeviceSynchronize() != cudaSuccess) st->failed = true;
            (r == 0 ? st->done0 : st->done1) = true;
        })
            .detach();
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
    while (std::chrono::steady_clock::now() < deadline && !(st->done0.load() && st->done1.load()))
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (!st->done0.load() || !st->done1.load() || st->failed.load()) {
        err = "tp_sync_recover: a card did not finish within " + std::to_string(wait_ms) + " ms after the abort";
        return false;
    }
    for (int r = 0; r < 2; ++r) {
        TpSync& s = pair[r];
        if (s.dev < 0) continue;
        const core::OnDevice on(s.dev);
        if (s.my_epoch) cudaMemset(s.my_epoch, 0, 8);
        if (s.arrive_cnt) cudaMemset(s.arrive_cnt, 0, 4);
        if (s.local_ready) cudaMemset(s.local_ready, 0, 8);
        if (s.link == TpLink::P2P && s.my_sig) cudaMemset(s.my_sig, 0, 8);
        // the head's counters and inboxes go back to zero too (a stale key or arrival would corrupt the next merge)
        if (s.head_epoch) cudaMemset(s.head_epoch, 0, 8);
        if (s.head_arrive) cudaMemset(s.head_arrive, 0, 4);
        if (s.head_row_arr) cudaMemset(s.head_row_arr, 0, (size_t) TpSync::kHeadMaxT * sizeof(uint32_t));
        if (s.rank == 0 && s.my_head_topk)
            cudaMemset(s.my_head_topk, 0,
                       (size_t) TpSync::kSlots * TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK *
                           sizeof(uint64_t));
        if (s.head_sig) cudaMemset(s.head_sig, 0, 8);
        s.sl_epoch = 0;   // the sliced all-reduce starts over: the areas' bytes are overwritten before each wait
    }
    if (pair[0].dma_bar) {
        auto* bar = (TpDmaBarrier*) pair[0].dma_bar;
        for (int r = 0; r < 2; ++r) {
            bar->sent[r].store(0);
            bar->posted[r].store(0);
            bar->summed[r].store(0);
        }
    }
    if (pair[0].h_region) std::memset(pair[0].h_region, 0, 6 * 256);   // abort, timeout, sig0, sig1, hsig0, hsig1 (inboxes keep their bytes: overwritten before the signal)
    return true;
}

void tp_allreduce_f32(const float* in_local, float* out, uint64_t n_elems, const TpSync& sync, void* stream) {
    uint64_t done = 0;
    while (done < n_elems) {
        const uint64_t n = std::min(sync.max_f32_elems, n_elems - done);
        const int n_vec = (int)(n >> 2);
        const float* const in = in_local + done;
        float* const o = out + done;
        if (n_vec <= kThreads1Blk * 8) {
            tp_allreduce_1blk<kThreads1Blk><<<1, kThreads1Blk, 0, (cudaStream_t) stream>>>(
                in, o, sync.my_recv_f32, sync.peer_recv_f32, n, sync.max_f32_elems, sync.rank, sync.my_epoch,
                sync.my_sig, sync.peer_sig, sync.h_abort, sync.h_timeout);
        } else {
            const int grid = (int) std::min<uint64_t>(kMaxBlocks, ((uint64_t) n_vec + kThreadsMulti - 1) / kThreadsMulti);
            tp_allreduce_multi<kThreadsMulti><<<grid, kThreadsMulti, 0, (cudaStream_t) stream>>>(
                in, o, sync.my_recv_f32, sync.peer_recv_f32, n, sync.max_f32_elems, sync.rank, sync.my_epoch,
                sync.my_sig, sync.peer_sig, sync.arrive_cnt, sync.local_ready, sync.h_abort, sync.h_timeout);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            // a launch that failed never ran: the peer's wait ends on the timeout, the window fails, the pair is
            // reset (tp_sync_recover). Log and return; the timeout path owns the failure.
            basalt::log::error("basalt", "tp_allreduce launch: %s", cudaGetErrorString(e));
            return;
        }
        done += n;
    }
}

// ---- the sliced prompt all-reduce.  Per epoch, on each rank's host thread:
//   begin: record `in` complete per slice (the caller's `produce` wrote them); rendezvous `sent` (the peer recorded
//          sl_used_ev of the epoch before, so its receive areas are free once that event completes); the copy stream
//          waits for both, then pushes the half of each slice the peer sums into the peer's FP32 area and records
//          sl_sent_ev[s]; rendezvous `posted` (the peer recorded this epoch's sl_sent_ev); the sum stream waits for
//          the peer's sl_used_ev and this rank's (the sums write the peer's BF16 area and `out16`), then per slice
//          for `in` and the peer's sl_sent_ev[s], sums this rank's half into `out16` and the peer's BF16 area and
//          records sl_sum_ev[s]; rendezvous `summed` (the peer recorded this epoch's sl_sum_ev); the all-gather
//          stream waits for this rank's sl_used_ev, then per slice for the peer's sl_sum_ev[s], copies the peer's
//          half into `out16` and records sl_ag_ev[s]
//   slice: `stream` waits for sl_sum_ev[s] and sl_ag_ev[s]
//   end:   record sl_used_ev after the caller's reads; the caller's stream waits for this rank's last send
// An event is re-recorded only past a rendezvous the other rank reaches after enqueueing its wait on it, and waited
// on only past a rendezvous the other rank reaches after recording it, so every wait sees the record of its own
// epoch.  The FP32 sends are copies (cudaMemcpyDefault) and the BF16 sums are the sum kernel's stores: into the
// peer's VRAM over P2P, or into the host region.
namespace {

// The sum of this rank's columns of one slice: rank 0's partial plus rank 1's in FP32 (on both ranks), rounded to
// BF16 once, into this rank's rows of `out16` and the peer's all-gather area.  Rows [nr] of `row_elems`, this
// rank's columns [c0, c0 + h), four at a time.
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_sliced_sum(const float* __restrict__ in_local, const float* __restrict__ recv, int recv_pitch, int recv_c0,
              uint16_t* __restrict__ out16, uint16_t* __restrict__ peer16, int nr, int row_elems, int c0, int h,
              int rank) {
    const int hv = h >> 2;
    const int64_t n_vec = (int64_t) nr * hv;
    for (int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x; i < n_vec;
         i += (int64_t) gridDim.x * kThreads) {
        const int64_t row = i / hv;
        const int64_t col = (i - row * hv) * 4;
        const int64_t at = row * row_elems + c0 + col;
        const float4 a = *reinterpret_cast<const float4*>(in_local + at);
        const float4 b = ld_cg_v4_f32(reinterpret_cast<const float4*>(recv + row * recv_pitch + recv_c0 + col));
        const float4 r0 = rank == 0 ? a : b, r1 = rank == 0 ? b : a;
        const __nv_bfloat162 lo = __floats2bfloat162_rn(r0.x + r1.x, r0.y + r1.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(r0.z + r1.z, r0.w + r1.w);
        const uint2 v = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        *reinterpret_cast<uint2*>(out16 + at) = v;
        *reinterpret_cast<uint2*>(peer16 + at) = v;
    }
}

}  // namespace

bool tp_sliced_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.sl_copy != nullptr && sync.dma_bar != nullptr && sync.my_recv_sl != nullptr &&
           sync.peer_recv_sl != nullptr && sync.my_recv_ag != nullptr && sync.peer_recv_ag != nullptr &&
           sync.peer_dev >= 0 && rows > 0 && row_elems > 0 && (row_elems & 7) == 0 &&
           (int64_t) rows * row_elems <= sync.sl_elems;
}

int tp_sliced_count(int rows) {
    // slices of more than 256 rows: the hc down product (fp8_a8_gemm_f32) takes one schedule for every token count
    // above 256, and the token tiling leaves each output's k reduction alone, so its rows come out as an unsliced
    // call's.  Slices of 2048 rows, at most four.
    return std::max(1, std::min({rows / 2048, 4, rows / 257}));
}

void tp_sliced_rows(const TpSliced& p, int s, int& r0, int& nr) {
    r0 = (int) ((int64_t) p.rows * s / p.slices);
    nr = (int) ((int64_t) p.rows * (s + 1) / p.slices) - r0;
}

TpSliced tp_sliced_begin(const float* in_local, uint16_t* out16, int rows, int row_elems, const TpSync& sync,
                         void* stream, const std::function<void(int r0, int nr)>& produce) {
    TpSliced p;
    p.in = in_local;
    p.out16 = out16;
    p.rows = rows;
    p.row_elems = row_elems;
    p.slices = tp_sliced_count(rows);
    if (!tp_sliced_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt", "tp_sliced_begin: %d rows of %d do not fit the receive area", rows, row_elems);
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    cudaStream_t cp = (cudaStream_t) sync.sl_copy;
    cudaStream_t ss = (cudaStream_t) sync.sl_sum;
    auto* bar = (TpDmaBarrier*) sync.dma_bar;
    const uint64_t ep = ++sync.sl_epoch;
    for (int s = 0; s < p.slices; ++s) {
        if (produce) {
            int r0 = 0, nr = 0;
            tp_sliced_rows(p, s, r0, nr);
            produce(r0, nr);
        }
        cudaEventRecord((cudaEvent_t) sync.sl_in_ev[s], cs);
    }
    if (!rendezvous(bar->sent, sync.rank, ep, sync.h_abort)) return p;
    cudaStreamWaitEvent(cp, (cudaEvent_t) sync.peer_sl_used_ev, 0);
    const int h = row_elems / 2;
    const size_t peer_c0 = (size_t) (1 - sync.rank) * (size_t) h;   // the columns the peer sums
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        const size_t off = (size_t) r0 * (size_t) row_elems + peer_c0;
        cudaStreamWaitEvent(cp, (cudaEvent_t) sync.sl_in_ev[s], 0);
        cudaMemcpy2DAsync(sync.peer_recv_sl + off, (size_t) row_elems * sizeof(float), in_local + off,
                          (size_t) row_elems * sizeof(float), (size_t) h * sizeof(float), (size_t) nr,
                          cudaMemcpyDefault, cp);
        cudaEventRecord((cudaEvent_t) sync.sl_sent_ev[s], cp);
    }
    if (!rendezvous(bar->posted, sync.rank, ep, sync.h_abort)) return p;
    cudaStreamWaitEvent(ss, (cudaEvent_t) sync.peer_sl_used_ev, 0);
    cudaStreamWaitEvent(ss, (cudaEvent_t) sync.sl_used_ev, 0);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        const size_t off = (size_t) r0 * (size_t) row_elems;
        cudaStreamWaitEvent(ss, (cudaEvent_t) sync.sl_in_ev[s], 0);
        cudaStreamWaitEvent(ss, (cudaEvent_t) sync.peer_sl_sent_ev[s], 0);
        const int64_t nv = (int64_t) nr * (h >> 2);
        const int blocks = (int) std::min<int64_t>(256, (nv + 255) / 256);
        const float* recv = sync.my_recv_sl + off;
        int recv_pitch = row_elems, recv_c0 = sync.rank * h;
        if (sync.sl_stage != nullptr) {   // the copy engine brings this rank's columns over; the sum reads VRAM
            float* const st = sync.sl_stage + (size_t) r0 * (size_t) h;
            cudaMemcpy2DAsync(st, (size_t) h * sizeof(float), recv + recv_c0, (size_t) row_elems * sizeof(float),
                              (size_t) h * sizeof(float), (size_t) nr, cudaMemcpyDefault, ss);
            recv = st;
            recv_pitch = h;
            recv_c0 = 0;
        }
        tp_sliced_sum<256><<<blocks, 256, 0, ss>>>(in_local + off, recv, recv_pitch, recv_c0, out16 + off,
                                                   sync.peer_recv_ag + off, nr, row_elems, sync.rank * h, h,
                                                   sync.rank);
        cudaEventRecord((cudaEvent_t) sync.sl_sum_ev[s], ss);
    }
    if (!rendezvous(bar->summed, sync.rank, ep, sync.h_abort)) return p;
    // the peer's sums of its columns into `out16` as each slice's land, beside the caller's work on the slices before
    cudaStream_t as = (cudaStream_t) sync.sl_ag;
    cudaStreamWaitEvent(as, (cudaEvent_t) sync.sl_used_ev, 0);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        const size_t pc = (size_t) r0 * (size_t) row_elems + peer_c0;
        cudaStreamWaitEvent(as, (cudaEvent_t) sync.peer_sl_sum_ev[s], 0);
        cudaMemcpy2DAsync(out16 + pc, (size_t) row_elems * sizeof(uint16_t), sync.my_recv_ag + pc,
                          (size_t) row_elems * sizeof(uint16_t), (size_t) h * sizeof(uint16_t), (size_t) nr,
                          cudaMemcpyDefault, as);
        cudaEventRecord((cudaEvent_t) sync.sl_ag_ev[s], as);
    }
    p.live = true;
    return p;
}

const uint16_t* tp_sliced_slice(const TpSliced& p, int s, const TpSync& sync, void* stream) {
    int r0 = 0, nr = 0;
    tp_sliced_rows(p, s, r0, nr);
    const size_t off = (size_t) r0 * (size_t) p.row_elems;
    if (!p.live) return p.out16 + off;   // aborted: the run fails at its finish, nothing waits on the link
    cudaStream_t cs = (cudaStream_t) stream;
    cudaStreamWaitEvent(cs, (cudaEvent_t) sync.sl_sum_ev[s], 0);
    cudaStreamWaitEvent(cs, (cudaEvent_t) sync.sl_ag_ev[s], 0);
    return p.out16 + off;
}

void tp_sliced_end(const TpSliced& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = (cudaStream_t) stream;
    cudaEventRecord((cudaEvent_t) sync.sl_used_ev, cs);
    cudaStreamWaitEvent(cs, (cudaEvent_t) sync.sl_sent_ev[p.slices - 1], 0);
}

}  // namespace basalt::model