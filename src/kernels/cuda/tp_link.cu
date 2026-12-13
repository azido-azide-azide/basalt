// src/kernels/cuda/tp_link.cu - the two-GPU tensor-parallel link: the pair's sync buffers over P2P or host memory
// and the FP32 all-reduce (include/basalt/model/tp_link.hpp).
//
// The mapped-host coherence law of the rig applies to every cross-card transfer (architecture/multi-gpu.md and the
// TP pitfalls): a plain store to mapped memory leaves the data dirty in the writer's L2 and a fence does not evict
// it - publish with st.global.wt, consume with ld.global.cg; a gpu-scope relay does not order a block's reads of a
// host-memory inbox, so every block acquires the peer's flag at system scope itself before reading it.
#include "basalt/model/tp_link.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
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

// The pair's buffers. Both links: the abort and timeout words and the signals in one mapped pinned host region
// (256 B cells, no false sharing), each rank's counters (my_epoch, arrive_cnt, local_ready) in its own VRAM. The
// mailboxes a rank's peer writes (my_sig, my_recv_f32): with P2P in the rank's own VRAM, the peer writing through
// peer access; with host memory in the region above the flag cells. A pair with an inbox of 65536 floats or more
// (the verifier's) also carries the LM head's hand-off: the head signal cells, rank 0's top-k inbox, and rank 0's
// local head scratch (head_epoch, head_arrive, head_r0_arg, head_row_arr on both ranks / rank 0).
bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, uint64_t max_f32_elems, TpLink link, std::string& err) {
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
    const bool head = max_f32_elems >= 65536;
    auto up = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const size_t cell = 256;   // [abort][timeout][sig0][sig1][hsig0][hsig1], one 256 B cell each
    const size_t words = 6 * cell;
    const size_t inbox = up((size_t) TpSync::kSlots * max_f32_elems * sizeof(float));
    const size_t topk = head
                              ? up((size_t) TpSync::kSlots * TpSync::kHeadMaxT * TpSync::kHeadSub *
                                   TpSync::kHeadMaxK * sizeof(uint64_t))
                              : 0;
    const size_t total = words + (host ? 2 * inbox + topk : 0);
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
    for (int r = 0; r < 2; ++r) {
        const int dev = r == 0 ? dev0 : dev1;
        TpSync& s = pair[r];
        s.dev = dev;
        s.peer_dev = r == 0 ? dev1 : dev0;
        s.rank = r;
        s.link = link;
        s.max_f32_elems = max_f32_elems;
        s.h_region = h;
        s.h_abort = reinterpret_cast<uint32_t*>(h);
        s.h_timeout = reinterpret_cast<uint32_t*>(h + cell);
        if (host) {
            s.my_sig = reinterpret_cast<uint64_t*>(h + 2 * cell + (size_t) r * cell);
            s.my_recv_f32 = reinterpret_cast<float*>(h + words + (size_t) r * inbox);
            if (head) {
                s.head_sig = reinterpret_cast<uint64_t*>(h + 4 * cell + (size_t) r * cell);
                if (r == 0) s.my_head_topk = reinterpret_cast<uint64_t*>(h + words + 2 * inbox);
            }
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
            uint32_t* har = nullptr;
            uint64_t* topk_d = nullptr;
            uint64_t* r0arg = nullptr;
            uint32_t* rrow = nullptr;
            const size_t r0_bytes = (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub * sizeof(uint64_t);
            const size_t rrow_bytes = (size_t) TpSync::kHeadMaxT * sizeof(uint32_t);
            bool ok = cudaMalloc((void**) &ep, 8) == cudaSuccess && cudaMalloc((void**) &ac, 4) == cudaSuccess &&
                      cudaMalloc((void**) &lr, 8) == cudaSuccess && cudaMemset(ep, 0, 8) == cudaSuccess &&
                      cudaMemset(ac, 0, 4) == cudaSuccess && cudaMemset(lr, 0, 8) == cudaSuccess &&
                      (!host && cudaMalloc((void**) &sig, 8) == cudaSuccess && cudaMemset(sig, 0, 8) == cudaSuccess &&
                       cudaMalloc((void**) &recv, (size_t) TpSync::kSlots * max_f32_elems * sizeof(float)) ==
                           cudaSuccess);
            if (head) {   // the head's epoch/signal pair and rank 0's inbox and scratch
                ok = ok && cudaMalloc((void**) &hep, 8) == cudaSuccess && cudaMalloc((void**) &har, 4) ==
                               cudaSuccess && cudaMemset(hep, 0, 8) == cudaSuccess && cudaMemset(har, 0, 4) ==
                           cudaSuccess;
                if (ok && !host)
                    ok = cudaMalloc((void**) &hsig, 8) == cudaSuccess && cudaMemset(hsig, 0, 8) == cudaSuccess;
                if (ok && !host && r == 0)
                    ok = cudaMalloc((void**) &topk_d, topk) == cudaSuccess && cudaMemset(topk_d, 0, topk) ==
                             cudaSuccess;
                if (ok && r == 0)
                    ok = cudaMalloc((void**) &r0arg, r0_bytes) == cudaSuccess &&
                         cudaMalloc((void**) &rrow, rrow_bytes) == cudaSuccess &&
                         cudaMemset(r0arg, 0, r0_bytes) == cudaSuccess && cudaMemset(rrow, 0, rrow_bytes) ==
                             cudaSuccess;
            }
            if (!ok) {
                (void) cudaGetLastError();
                err = "tp_sync_alloc: cannot allocate the sync buffers on CUDA" + std::to_string(dev);
                return false;
            }
            s.my_epoch = ep;
            s.arrive_cnt = ac;
            s.local_ready = lr;
            if (head) {
                s.head_epoch = hep;
                s.head_arrive = har;
                if (r == 0) {
                    s.head_r0_arg = r0arg;
                    s.head_row_arr = rrow;
                }
            }
            if (!host) {
                s.my_sig = sig;
                s.my_recv_f32 = recv;
                if (head) {
                    s.head_sig = hsig;
                    if (r == 0) s.my_head_topk = topk_d;
                }
            }
        }
    }
    pair[0].peer_sig = pair[1].my_sig;
    pair[1].peer_sig = pair[0].my_sig;
    pair[0].peer_recv_f32 = pair[1].my_recv_f32;
    pair[1].peer_recv_f32 = pair[0].my_recv_f32;
    if (head) {
        pair[0].peer_head_sig = pair[1].head_sig;
        pair[1].peer_head_sig = pair[0].head_sig;
        pair[0].peer_head_topk = pair[0].my_head_topk;   // rank 0 reads its own inbox; the field documents the pair
        pair[1].peer_head_topk = pair[0].my_head_topk;   // rank 1 pushes into rank 0's inbox
    }
    return true;
}

void tp_sync_free(TpSync pair[2]) {
    for (int r = 0; r < 2; ++r) {
        TpSync& s = pair[r];
        if (s.dev < 0) continue;
        {
            const core::OnDevice on(s.dev);
            if (s.my_epoch) cudaFree(s.my_epoch);
            if (s.arrive_cnt) cudaFree(s.arrive_cnt);
            if (s.local_ready) cudaFree(s.local_ready);
            if (s.link == TpLink::P2P) {
                if (s.my_sig) cudaFree(s.my_sig);
                if (s.my_recv_f32) cudaFree(s.my_recv_f32);
            }
            if (s.head_epoch) cudaFree(s.head_epoch);
            if (s.head_arrive) cudaFree(s.head_arrive);
            if (s.head_r0_arg) cudaFree(s.head_r0_arg);
            if (s.head_row_arr) cudaFree(s.head_row_arr);
            if (s.link == TpLink::P2P && s.head_sig) cudaFree(s.head_sig);
            if (s.link == TpLink::P2P && s.my_head_topk) cudaFree(s.my_head_topk);
        }
    }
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

}  // namespace basalt::model