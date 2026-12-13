// tests/models/qwen4exp/kernels/tp_link_parity.cu - the TP link's FP32 all-reduce on both links (P2P and host
// memory) against a host reference: both ranks bitwise equal to each other and to rank0_in + rank1_in computed on
// the host, for a single-block payload, a multi-block payload, and an inbox-chunked payload. GPU, synthetic, no
// model. Exit 77 when the box has fewer than two cards (ctest skips).
#include "basalt/model/tp_link.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/on_device.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::model;

static int failures = 0;

// deterministic inputs, distinct per rank (an a+a case would hide an order bug)
static void fill(std::vector<float>& v, uint32_t seed) {
    uint32_t s = seed;
    for (float& x : v) {
        s = s * 1664525u + 1013904223u;
        x = (float) ((int) (s >> 8) % 2001 - 1000) / 250.0f;
    }
}

static bool run_case(TpLink link, uint64_t n_elems, uint64_t cap, const char* what) {
    std::vector<float> a((size_t) n_elems), b((size_t) n_elems);
    fill(a, 12345u);
    fill(b, 6789u);
    TpSync pair[2];
    std::string err;
    if (!tp_sync_alloc(pair, 0, 1, cap, 0, link, err)) {
        std::printf("FAIL %s: alloc: %s\n", what, err.c_str());
        return false;
    }
    float *in0 = nullptr, *out0 = nullptr, *in1 = nullptr, *out1 = nullptr;
    {
        const basalt::core::OnDevice on(0);
        if (cudaMalloc((void**) &in0, n_elems * 4) != cudaSuccess || cudaMalloc((void**) &out0, n_elems * 4) != cudaSuccess) {
            std::printf("FAIL %s: cudaMalloc rank 0\n", what);
            tp_sync_free(pair);
            return false;
        }
        cudaMemcpy(in0, a.data(), n_elems * 4, cudaMemcpyHostToDevice);
    }
    {
        const basalt::core::OnDevice on(1);
        if (cudaMalloc((void**) &in1, n_elems * 4) != cudaSuccess || cudaMalloc((void**) &out1, n_elems * 4) != cudaSuccess) {
            std::printf("FAIL %s: cudaMalloc rank 1\n", what);
            tp_sync_free(pair);
            return false;
        }
        cudaMemcpy(in1, b.data(), n_elems * 4, cudaMemcpyHostToDevice);
    }
    // both ranks' kernels run at once: each pushes its partial, signals, and waits for the peer's signal
    cudaStream_t s0 = nullptr, s1 = nullptr;
    {
        const basalt::core::OnDevice on(0);
        cudaStreamCreate(&s0);
        tp_allreduce_f32(in0, out0, n_elems, pair[0], s0);
    }
    {
        const basalt::core::OnDevice on(1);
        cudaStreamCreate(&s1);
        tp_allreduce_f32(in1, out1, n_elems, pair[1], s1);
    }
    std::vector<float> r0((size_t) n_elems), r1((size_t) n_elems);
    {
        const basalt::core::OnDevice on(0);
        cudaStreamSynchronize(s0);
        cudaMemcpy(r0.data(), out0, n_elems * 4, cudaMemcpyDeviceToHost);
        cudaStreamDestroy(s0);
    }
    {
        const basalt::core::OnDevice on(1);
        cudaStreamSynchronize(s1);
        cudaMemcpy(r1.data(), out1, n_elems * 4, cudaMemcpyDeviceToHost);
        cudaStreamDestroy(s1);
    }
    const bool timed_out = tp_sync_timed_out(pair[0]);
    cudaFree(in0);
    cudaFree(out0);
    cudaFree(in1);
    cudaFree(out1);
    tp_sync_free(pair);
    if (timed_out) {
        std::printf("FAIL %s: the pair timed out\n", what);
        ++failures;
        return false;
    }
    bool ok = true;
    for (uint64_t i = 0; i < n_elems; ++i) {
        const float want = a[(size_t) i] + b[(size_t) i];   // host FP32: the same IEEE sum the kernel must hold
        if (std::memcmp(&r0[(size_t) i], &want, 4) != 0 || std::memcmp(&r1[(size_t) i], &want, 4) != 0) {
            std::printf("FAIL %s: elem %llu: rank0 %f rank1 %f want %f\n", what, (unsigned long long) i, r0[(size_t) i],
                        r1[(size_t) i], want);
            ok = false;
            break;
        }
    }
    if (!ok) ++failures;
    else std::printf("ok %s (%llu elems, cap %llu)\n", what, (unsigned long long) n_elems, (unsigned long long) cap);
    return ok;
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) return 77;   // skip: fewer than two cards
    int tried = 0;
    basalt::core::enable_peer_access(2, tried);   // the P2P link needs peer access both ways
    TpLink link;
    std::string err;
    // the host link runs on every pair; P2P only when the cards have it (otherwise --diag-tensor-link host is the
    // pair's only option, and this test's P2P cases skip with a note)
    const bool p2p_ok = tp_link_choose(0, 1, "", link, err) && link == TpLink::P2P;
    if (!run_case(TpLink::Host, 2048, 65536, "host single-block")) return failures ? 1 : 0;
    if (!run_case(TpLink::Host, 16384, 65536, "host single-block full")) return failures ? 1 : 0;
    if (!run_case(TpLink::Host, 32768, 65536, "host multi-block")) return failures ? 1 : 0;
    if (!run_case(TpLink::Host, 200000, 65536, "host chunked (4 pieces)")) return failures ? 1 : 0;
    if (p2p_ok) {
        if (!run_case(TpLink::P2P, 2048, 65536, "p2p single-block")) return failures ? 1 : 0;
        if (!run_case(TpLink::P2P, 32768, 65536, "p2p multi-block")) return failures ? 1 : 0;
        if (!run_case(TpLink::P2P, 200000, 65536, "p2p chunked (4 pieces)")) return failures ? 1 : 0;
    } else {
        std::printf("note: no P2P between CUDA0 and CUDA1 (%s); P2P cases skipped\n", err.empty() ? "no peer access" : err.c_str());
    }
    if (failures) {
        std::printf("tp_link_parity: %d failures\n", failures);
        return 1;
    }
    std::printf("tp_link_parity: all cases passed\n");
    return 0;
}