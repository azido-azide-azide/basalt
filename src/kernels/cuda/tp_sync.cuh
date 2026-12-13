// src/kernels/cuda/tp_sync.cuh - the device-side flag, store and load helpers the two-GPU kernels share
// (tp_link.cu's all-reduce, tp_head.cu's LM-head hand-off).  System-scope release/acquire epoch flags and
// write-through / cache-global-bypass accesses, per the rig's mapped-host coherence law: a plain store to mapped
// memory stays dirty in the writer's L2, so every cross-card value is published with st.global.wt (or a
// st.release.sys flag) and consumed with ld.global.cg (or ld.acquire.sys).
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::model::tp_detail {

// A wait times out after ~10 s of clock: a window that spins this long is stuck, and the pair is failed and reset
// (tp_sync_recover) rather than left spinning.
constexpr uint64_t kTimeoutCycles = 15000000000ULL;

__device__ __forceinline__ void st_release_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_gpu_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

// A wait that sees the abort word or times out marks the pair failed (the host fails the window and resets it) and
// raises the abort word, which ends every other wait of the pair on both cards at once.
__device__ __forceinline__ void give_up(const uint32_t* abort_f, uint32_t* timeout_f) {
    *reinterpret_cast<volatile uint32_t*>(timeout_f) = 1u;
    atomicExch(const_cast<uint32_t*>(abort_f), 1u);
    __threadfence_system();
}

__device__ __forceinline__ void spin_wait_sys(const uint64_t* sig, uint64_t target, const uint32_t* abort_f,
                                              uint32_t* timeout_f) {
    const uint64_t t0 = clock64();
    uint32_t spins = 0;
    while (ld_acquire_sys_u64(sig) < target) {
        if ((++spins & 1023u) == 0u &&
            (*reinterpret_cast<const volatile uint32_t*>(abort_f) != 0u || (clock64() - t0) > kTimeoutCycles)) {
            give_up(abort_f, timeout_f);
            return;
        }
    }
}

__device__ __forceinline__ void spin_wait_gpu(const uint64_t* sig, uint64_t target, const uint32_t* abort_f,
                                              uint32_t* timeout_f) {
    const uint64_t t0 = clock64();
    uint32_t spins = 0;
    while (ld_acquire_gpu_u64(sig) < target) {
        if ((++spins & 1023u) == 0u &&
            (*reinterpret_cast<const volatile uint32_t*>(abort_f) != 0u || (clock64() - t0) > kTimeoutCycles)) {
            give_up(abort_f, timeout_f);
            return;
        }
    }
}

__device__ __forceinline__ void st_wt_v4_f32(float4* p, float4 v) {
    asm volatile("st.global.wt.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}
__device__ __forceinline__ void st_wt_v4_u32(uint4* p, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}
__device__ __forceinline__ float4 ld_cg_v4_f32(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}
__device__ __forceinline__ void st_wt_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.global.wt.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t ld_cg_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

// The head's order key: a strict total order over (value, id) matching the sampler's - a larger finite value wins,
// equal values take the lower token id, -inf and NaN take no part (key 0).  The float's monotonic bit pattern is
// the key's high word; 0xffffffff - id is the low word, so a greater key is a greater value or an equal value with
// a smaller id.
__device__ __forceinline__ uint64_t tp_head_order_key(float v, int32_t id) {
    if (isnan(v) || v == -INFINITY) return 0ull;
    if (v == 0.0f) v = 0.0f;   // fold -0 into +0: one bits-pattern per value
    const uint32_t b = __float_as_uint(v);
    const uint32_t ord = (b & 0x80000000u) != 0u ? ~b : (b ^ 0x80000000u);
    return ((uint64_t) ord << 32) | (uint32_t) (0xffffffffu - (uint32_t) id);
}
__device__ __forceinline__ float tp_head_key_val(uint64_t key) {
    const uint32_t o = (uint32_t) (key >> 32);
    return __uint_as_float((o & 0x80000000u) != 0u ? (o ^ 0x80000000u) : ~o);
}
__device__ __forceinline__ int32_t tp_head_key_id(uint64_t key) {
    return (int32_t) (0xffffffffu - (uint32_t) key);
}

struct TpHeadKeyDesc {
    __device__ __forceinline__ bool operator()(uint64_t a, uint64_t b) const { return a > b; }
};

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, v, o);
        if (other > v) v = other;
    }
    return v;
}

}  // namespace basalt::model::tp_detail