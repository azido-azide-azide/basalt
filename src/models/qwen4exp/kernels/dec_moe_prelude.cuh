// src/models/qwen4exp/kernels/dec_moe_prelude.cuh - what every dec_moe TU (dec_moe.cu and the dec_moe_peer_*.cu) starts from: the shared expert
// kernels' device code and the peer mixer's recurrence, then dec_moe.cuh on top of them.
#pragma once
#define IQ_DEV_ONLY
#include "../../../kernels/cuda/iq_kernels.cu"
#undef IQ_DEV_ONLY

#define FZ_DEV_ONLY
#include "../../../kernels/cuda/gdn_window.cu"   // the peer mixer item's recurrence (device code only)
#undef FZ_DEV_ONLY
#include "dec_moe.cuh"   // DEC_MOE: the decode MoE tail's device code, on the shared row dots

// v18 (12-16): bound + identity for the DOORBELL handshake waits (dec_moe_kernels's dm_wait_kernel peer_done/host_flag,
// dec_moe_host's dm_mix_wait/dm_mix_combine, dec_moe_peer's mseq/seq doorbells). A wait past kDmHandoffBoundNs
// records wait_abort_code_of(kWaitDoorbell, kind, ring, block) into the global word (wait_abort.hpp) and falls
// through: the window ends with a NAMED waiter (window_intact) instead of burning the 8 s stall watchdog whose
// kill/restart wave took the v17 window harness down mid-trap (12-16 incident). kind: 10 peer_done, 11 host_flag,
// 12 mix done, 13 mix combine done, 14 peer mseq, 15 peer seq.
#include "basalt/kernels/wait_abort.hpp"
#ifndef BASALT_DM_BOUND_S
#define BASALT_DM_BOUND_S 5
#endif
constexpr unsigned long long kDmHandoffBoundNs = (unsigned long long)BASALT_DM_BOUND_S * 1000000000ull;   // default 5 s < the 8 s watchdog; diagnostic builds pass -DBASALT_DM_BOUND_S=180

__device__ __forceinline__ unsigned long long dm_hs_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ bool dm_handoff_expired(const volatile uint32_t* word, uint32_t ring,
                                                   unsigned long long t0, unsigned long long* gabort, unsigned kind) {
    const unsigned long long el = dm_hs_now() - t0;
    return el > basalt::kernels::kWaitPollNs &&
           basalt::kernels::wait_give_up(gabort, el, kDmHandoffBoundNs,
                                         basalt::kernels::wait_abort_code_of(basalt::kernels::kWaitDoorbell, kind, ring, blockIdx.x));
}
