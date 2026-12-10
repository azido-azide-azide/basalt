// tests/core/tp_mailbox_test.cpp - the two-card mailbox exchange gives the same bits on both cards for every
// payload shape (BF16 sum, fused residual add, FP32 sum), survives CUDA-graph capture and replay, refuses a
// round whose cards disagree on its geometry, finishes a lost-peer exchange by reporting the hang word, and
// carries each payload size through a loose time bound.  Every round enqueues rank 1 first - the protocol's
// order (tp_mailbox.cu's n_agree: rank 1 writes the slot's geometry, rank 0's compares), and the graphs are
// captured and launched rank 1 first as the pair's drivers do.  Needs two GPUs; exits 77 without them.
#include "basalt/core/tp_mailbox.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++failures;
}

// Which payload path a mailbox opened with: device VMM or the pinned block.
const char* path_name(bool device) { return device ? "device" : "pinned"; }

// The host model of the combines, in the same rounding order as the kernels.
uint16_t rn_bf16(float f) {
    __nv_bfloat16 h = __float2bfloat16_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
float to_f(uint16_t u) {
    __nv_bfloat16 h;
    std::memcpy(&h, &u, 2);
    return __bfloat162float(h);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---- CPU-only cases: the per-wire equal-bits rules + the BASALT_TP_WIRE knob (no CUDA) ----
//
// These run before the GPU gate, so a CPU-only compile proves them without a pair (the pair suite in main()
// still exits 77 without a free pair; that is correct, not a failure).  The two combine references below
// mirror the kernel functors' arithmetic EXACTLY - AddBf16 / AddF32 in src/core/tp_mailbox.cu: same
// intrinsics, same operand order, same single rounding at the residual.  The GPU tests in main() tie the
// kernels to these same references at window time; these cases pin the rules themselves.

// The BF16 arm's per-value combine (mirrors AddBf16): publish rounds this card's fp32 partial to bf16; the
// combine widens the residual and both rounded partials to fp32, adds them left-associatively (as the kernel's
// expression does) and rounds the sum ONCE back into the residual.
uint16_t wire_bf16_add(uint16_t base_bits, float own_raw, float peer_raw) {
    const float x = to_f(base_bits);
    const float a = to_f(rn_bf16(own_raw));   // the publish rounds the partial before it crosses
    const float b = to_f(rn_bf16(peer_raw));
    return rn_bf16(x + a + b);                // one rounding at the residual
}
// The FP32 arm's per-value combine (mirrors AddF32): the RAW fp32 partials cross; the combine widens the
// residual, adds the two PARTIALS to each other first (the sub-sum is what makes it order-independent - the
// two cards swap own/peer and fp32 add commutes), then the residual, rounding the sum ONCE back into the
// residual.
uint16_t wire_f32_add(uint16_t base_bits, float own_raw, float peer_raw) {
    const float x = to_f(base_bits);
    return rn_bf16(x + (own_raw + peer_raw)); // fp32 adds, one rounding at the residual
}

void cpu_wire_cases() {
    std::printf("-- cpu: the per-wire equal-bits rules + the BASALT_TP_WIRE knob (no GPU) --\n");
    std::mt19937 rng(20261210);
    const auto uniform = [&rng]() { return (rng() / float(rng.max())) * 2.0f - 1.0f; };

    // (a) the BF16 arm reproduces today's rounding bit-for-bit: publish rounds each partial to bf16, the
    // combine is rn_bf16(fp32(base) + fp32(own_b) + fp32(peer_b)) - one rounding at the residual.  The arm's
    // bits equal the reference exactly over the production activation range, the partial pre-rounding is
    // observable, and the combine is order-invariant in that range.
    {
        const long N = 200000;
        long mism = 0, partial_rounding_matters = 0, order_mism = 0;
        for (long t = 0; t < N; ++t) {
            const uint16_t base = rn_bf16(uniform() * 2.0f);   // residual rows: the activation range
            const float own = uniform() * 2.0f;                 // the cards' fp32 column-parallel partials
            const float peer = uniform() * 2.0f;
            const uint16_t got = wire_bf16_add(base, own, peer);
            const uint16_t want = rn_bf16(to_f(base) + to_f(rn_bf16(own)) + to_f(rn_bf16(peer)));
            if (got != want) ++mism;
            // the partial pre-rounding is observable: adding the RAW partials (no bf16 rounding at publish)
            // differs wherever rounding the partial moves the residual's single rounding
            if (got != rn_bf16(to_f(base) + own + peer)) ++partial_rounding_matters;
            // order-invariance in the production range: the two cards swap own/peer
            if (wire_bf16_add(base, own, peer) != wire_bf16_add(base, peer, own)) ++order_mism;
        }
        check(mism == 0, "bf16 arm reproduces today's rounding bit-for-bit over " + std::to_string(N) +
                             " activation-range inputs (" + std::to_string(mism) + " mismatches)");
        check(partial_rounding_matters > 0, "bf16 arm rounds the partials before they cross (observable on " +
                                                std::to_string(partial_rounding_matters) + " of " + std::to_string(N) + ")");
        // The bf16 arm's left-associative combine is order-invariant in the activation range - the production
        // regime the GPU suite exercises.  It is NOT unconditionally so: at wide exponent gaps (a residual and
        // a partial differing by more than ~2^16) an fp32 intermediate can round, and (base+own)+peer vs
        // (base+peer)+own land on opposite sides of a bf16 midpoint - measured 3/200k at 2^-10..2^10 and
        // 568/200k at 2^-24..2^24.  The fp32 arm's re-associated combine (3f9e0fbf2) is the order-independent
        // one; the bf16 arm is the pre-knob baseline and stays byte-identical, so the limit is documented,
        // not fixed here.
        check(order_mism == 0, "bf16 arm combine is order-invariant in the activation range (" +
                                   std::to_string(order_mism) + " own/peer mismatches over " + std::to_string(N) + ")");
    }

    // (b) the FP32 arm performs fp32 adds then exactly ONE rounding at the residual: the raw fp32 partials
    // cross, the combine is rn_bf16(fp32(base) + (fp32(own) + fp32(peer))).  It differs from the bf16 arm
    // wherever the partial pre-rounding matters (the raw bytes cross), it is order-invariant unconditionally
    // (fp32 add commutes), and rounding an intermediate instead of the residual's single rounding differs.
    {
        const long N = 200000;
        long mism = 0, differs_from_bf16 = 0, order_mism = 0, subsum_round_diff = 0;
        for (long t = 0; t < N; ++t) {
            const uint16_t base = rn_bf16(uniform() * 2.0f);
            const float own = uniform() * 8.0f;   // wider range to hit the single-vs-intermediate midpoints
            const float peer = uniform() * 8.0f;
            const uint16_t got = wire_f32_add(base, own, peer);
            const uint16_t want = rn_bf16(to_f(base) + (own + peer));   // fp32 adds, one rounding
            if (got != want) ++mism;
            // raw fp32 crossing: differs from the bf16 arm wherever rounding the partial moves the residual
            if (got != wire_bf16_add(base, own, peer)) ++differs_from_bf16;
            // order-invariance is unconditional (fp32 add commutes: own+peer == peer+own)
            if (wire_f32_add(base, own, peer) != wire_f32_add(base, peer, own)) ++order_mism;
            // exactly ONE rounding at the residual: rounding the partial sub-sum to bf16 first differs
            if (got != rn_bf16(to_f(base) + to_f(rn_bf16(own + peer)))) ++subsum_round_diff;
        }
        check(mism == 0, "fp32 arm = fp32 adds then one rounding at the residual over " + std::to_string(N) +
                             " inputs (" + std::to_string(mism) + " mismatches)");
        check(differs_from_bf16 > 0, "fp32 arm crosses the RAW partials (differs from the bf16 arm on " +
                                         std::to_string(differs_from_bf16) + " of " + std::to_string(N) + ")");
        check(order_mism == 0, "fp32 arm combine is order-invariant (commutative sub-sum): " +
                                   std::to_string(order_mism) + " own/peer mismatches over " + std::to_string(N));
        check(subsum_round_diff > 0, "fp32 arm rounds exactly once at the residual (a bf16-rounded sub-sum "
                                         "differs on " + std::to_string(subsum_round_diff) + " of " + std::to_string(N) + ")");
    }

    // (c) order-invariance at WIDE exponent gaps, where the two arms diverge: the fp32 arm stays bit-identical
    // under an own/peer swap (its sub-sum is commutative), while the bf16 arm's left-associative combine can
    // diverge - the measured reason the fp32 wire re-associated to base + (own + peer).
    {
        const long N = 200000;
        long f32_order_mism = 0, bf16_order_mism = 0;
        for (long t = 0; t < N; ++t) {
            const auto wide = [&]() { return std::copysign(std::pow(2.0f, float(rng() % 49) - 24.0f), uniform()); };
            const uint16_t base = rn_bf16(wide());
            const float own = wide();
            const float peer = wide();
            if (wire_f32_add(base, own, peer) != wire_f32_add(base, peer, own)) ++f32_order_mism;
            if (wire_bf16_add(base, own, peer) != wire_bf16_add(base, peer, own)) ++bf16_order_mism;
        }
        check(f32_order_mism == 0, "fp32 arm order-invariant at wide exponent gaps (" + std::to_string(f32_order_mism) +
                                       " mismatches over " + std::to_string(N) + ")");
        // The bf16 arm is EXPECTED to diverge here sometimes (its left-associative combine is not
        // unconditionally order-invariant - see the note in case (a)); the count is recorded, not failed.
        std::printf("note: bf16 arm own/peer mismatches at wide gaps: %ld/%ld (documented limit, not a failure)\n",
                    bf16_order_mism, N);
    }

    // (d) BASALT_TP_WIRE unset selects bf16: the parse returns the default arm, and the routing sends every
    // exchange to the bf16 wire - the path the pre-knob baseline always took (byte-identical routing).
    {
        bool wire_f32 = true;
        std::string err = "sentinel";
        const bool ok = tp_wire_parse(nullptr, wire_f32, err);   // unset
        check(ok && !wire_f32, "BASALT_TP_WIRE unset selects the default bf16 arm");
        // and with the knob unset, no exchange crosses fp32 regardless of size (the pre-knob routing)
        check(!tp_wire_uses_f32(false, 8, 1 << 20) && !tp_wire_uses_f32(false, size_t(1) << 20, 1 << 20),
              "knob unset routes every exchange to the bf16 wire (pre-knob baseline)");
        // an explicit "bf16" is the same arm; "fp32" selects the fp32 arm
        check(tp_wire_parse("bf16", wire_f32, err) && !wire_f32, "BASALT_TP_WIRE=bf16 selects the bf16 arm");
        check(tp_wire_parse("fp32", wire_f32, err) && wire_f32, "BASALT_TP_WIRE=fp32 selects the fp32 arm");
    }

    // (e) an invalid BASALT_TP_WIRE value is rejected, never silently defaulted: empty-but-set, wrong case,
    // stray whitespace, and nonsense all fail with a message that names the problem.
    {
        const std::vector<std::string> bad = {"", "FP32", "BF16", "fp32 ", " bf16", "fp16", "bf32", "0", "1",
                                              "true", "float", "fp32\n", "bf16,fp32"};
        long rejected = 0;
        bool empty_named = false;
        for (const std::string& v : bad) {
            bool wire_f32 = true;
            std::string err;
            if (!tp_wire_parse(v.c_str(), wire_f32, err)) {
                ++rejected;
                if (v.empty() && err.find("set but empty") != std::string::npos) empty_named = true;
            }
        }
        check(rejected == (long) bad.size(), "every invalid BASALT_TP_WIRE value is rejected (" +
                                                 std::to_string(rejected) + "/" + std::to_string(bad.size()) + ")");
        check(empty_named, "the empty-but-set case names itself in the refusal");
    }

    // the capped-mode guard: an exchange whose fp32 payload (n*4) exceeds the slot stays on the bf16 wire,
    // while decode-window-sized exchanges (n*4 within the slot) cross fp32.  This is the payload-fit cap the
    // wire knob falls back to when the doubled VMM region does not take - at the production geometry (a
    // 4096-token chunk over a 5120-wide residual) the whole-chunk prefill exchange is exactly twice the
    // BF16-sized slot, so it stays bf16 while a 16-row decode window (320 KiB) crosses fp32.
    {
        const size_t chunk_tokens = 4096, n_embd = 5120;
        const size_t slot = chunk_tokens * n_embd * 2;   // the BF16-sized slot (capped mode)
        const size_t prefill_n = chunk_tokens * n_embd;  // a whole-chunk prefill exchange
        const size_t decode_n = size_t(16) * n_embd;     // a decode window (16 rows)
        check(!tp_wire_uses_f32(true, prefill_n, slot),
              "capped mode: an oversized fp32 exchange (whole-chunk prefill, n*4 = 2x slot) stays on the bf16 wire");
        check(tp_wire_uses_f32(true, decode_n, slot),
              "capped mode: a decode-window exchange crosses fp32 (payload fits the slot)");
        check(tp_wire_uses_f32(true, slot / 4, slot) && !tp_wire_uses_f32(true, slot / 4 + 1, slot),
              "the cap bound is exact: n*4 == slot crosses fp32, n*4 > slot stays bf16");
    }
}

}  // namespace

int main() {
    // The CPU-only cases run first (no CUDA): the per-wire equal-bits rules + the knob's parse/routing, green
    // on a CPU-only compile.  The pair suite below still needs a free pair; it exits 77 without one (skip =
    // green under ctest's SKIP_RETURN_CODE), but a CPU-case failure is reported as a failure either way.
    cpu_wire_cases();
    const int cpu_failures = failures;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) {
        if (cpu_failures) {
            std::printf("FAIL: %d cpu-wire failures (no GPUs to run the pair suite)\n", cpu_failures);
            return 1;
        }
        std::printf("SKIP: needs two GPUs\n");
        return 77;
    }

    const size_t kBytes = 1 << 20;  // the largest slot payload the mailbox opens with
    const size_t kSlots = 16;
    TpMailbox mb;
    std::string err;
    if (!mb.open(0, 1, kSlots, kBytes, err)) {
        std::printf("FAIL: open: %s\n", err.c_str());
        return 1;
    }
    std::printf("note: payload path = %s (slot %zu B)\n", path_name(mb.device_payload()), mb.slot_bytes());
    cudaStream_t s0, s1;
    cudaSetDevice(0);
    cudaStreamCreate(&s0);
    cudaSetDevice(1);
    cudaStreamCreate(&s1);

    std::mt19937 rng(1234);
    const std::vector<size_t> vec_counts = {8, 64, 640, 10240};  // 16 B .. 160 KiB of BF16 payload
    size_t slot = 0;
    for (size_t vecs : vec_counts) {
        const size_t nbf = vecs * 8;
        std::vector<uint16_t> h0(nbf), h1(nbf);
        for (size_t i = 0; i < nbf; ++i) {
            h0[i] = rn_bf16((rng() / float(rng.max())) * 4.0f - 2.0f);
            h1[i] = rn_bf16((rng() / float(rng.max())) * 4.0f - 2.0f);
        }
        uint16_t *p0, *p1;
        cudaSetDevice(0);
        cudaMalloc(&p0, nbf * 2);
        cudaMemcpy(p0, h0.data(), nbf * 2, cudaMemcpyHostToDevice);
        cudaSetDevice(1);
        cudaMalloc(&p1, nbf * 2);
        cudaMemcpy(p1, h1.data(), nbf * 2, cudaMemcpyHostToDevice);
        // a few rounds in a row: every round replaces both cards' values with their sum's rounding
        std::vector<uint16_t> a = h0, b = h1;
        bool ok = true;
        for (int round = 0; round < 4 && ok; ++round) {
            slot = (slot + 1) % kSlots;
            cudaSetDevice(1);
            if (!mb.exchange_bf16(1, slot, p1, nbf * 2, s1, err)) { ok = false; break; }
            cudaSetDevice(0);
            if (!mb.exchange_bf16(0, slot, p0, nbf * 2, s0, err)) { ok = false; break; }
            cudaStreamSynchronize(s1);
            cudaStreamSynchronize(s0);
            for (size_t i = 0; i < nbf; ++i) {
                const uint16_t s = rn_bf16(to_f(a[i]) + to_f(b[i]));
                a[i] = b[i] = s;
            }
        }
        std::vector<uint16_t> r0(nbf), r1(nbf);
        cudaSetDevice(0);
        cudaMemcpy(r0.data(), p0, nbf * 2, cudaMemcpyDeviceToHost);
        cudaSetDevice(1);
        cudaMemcpy(r1.data(), p1, nbf * 2, cudaMemcpyDeviceToHost);
        ok = ok && r0 == a && r1 == b && r0 == r1;
        check(ok, "bf16 sum exchange of " + std::to_string(nbf * 2) + " bytes over 4 rounds");
        cudaSetDevice(0);
        cudaFree(p0);
        cudaSetDevice(1);
        cudaFree(p1);
        mb.close();   // the shape's slots are 2 MiB per slot: give them back before the next shape opens its own
        if (!mb.open(0, 1, 16, kBytes, err)) { std::printf("FAIL: reopen: %s\n", err.c_str()); return 1; }
        }

    // the fused residual add: base = bf16(fp32(base) + fp32(bf16(mine0)) + fp32(bf16(mine1)))
    {
        const size_t nval = 640 * 8;
        std::vector<float> m0(nval), m1(nval);
        std::vector<uint16_t> base(nval);
        for (size_t i = 0; i < nval; ++i) {
            m0[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            m1[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            base[i] = rn_bf16((rng() / float(rng.max())) * 8.0f - 4.0f);
        }
        std::vector<uint16_t> want(nval);
        for (size_t i = 0; i < nval; ++i)
            want[i] = rn_bf16(to_f(base[i]) + to_f(rn_bf16(m0[i])) + to_f(rn_bf16(m1[i])));
        float *d0, *d1;
        uint16_t *b0, *b1;
        cudaSetDevice(0);
        cudaMalloc(&d0, nval * 4);
        cudaMalloc(&b0, nval * 2);
        cudaMemcpy(d0, m0.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b0, base.data(), nval * 2, cudaMemcpyHostToDevice);
        cudaSetDevice(1);
        cudaMalloc(&d1, nval * 4);
        cudaMalloc(&b1, nval * 2);
        cudaMemcpy(d1, m1.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b1, base.data(), nval * 2, cudaMemcpyHostToDevice);
        bool ok = true;
        for (int round = 0; round < 3; ++round) {
            slot = (slot + 1) % kSlots;
            cudaSetDevice(1);
            ok = ok && mb.exchange_add_bf16(1, slot, d1, b1, nval, s1, err);
            cudaSetDevice(0);
            ok = ok && mb.exchange_add_bf16(0, slot, d0, b0, nval, s0, err);
            cudaStreamSynchronize(s1);
            cudaStreamSynchronize(s0);
            for (size_t i = 0; i < nval; ++i)
                want[i] = base[i] = rn_bf16(to_f(base[i]) + to_f(rn_bf16(m0[i])) + to_f(rn_bf16(m1[i])));
        }
        std::vector<uint16_t> r(nval);
        cudaSetDevice(0);
        cudaMemcpy(r.data(), b0, nval * 2, cudaMemcpyDeviceToHost);
        ok = ok && r == want;
        cudaSetDevice(1);
        cudaMemcpy(r.data(), b1, nval * 2, cudaMemcpyDeviceToHost);
        ok = ok && r == want;
        check(ok, "fused residual-add exchange over 3 rounds, equal bits on both cards");
        cudaSetDevice(0);
        cudaFree(d0);
        cudaFree(b0);
        cudaSetDevice(1);
        cudaFree(d1);
        cudaFree(b1);
    }

    // ---- TP-6: the FP32-wire fused add (BASALT_TP_WIRE=fp32).  base = bf16(fp32(base) + (fp32(mine0) + fp32(mine1)))
    // with the RAW fp32 partials crossing the wire (no per-partial BF16 rounding); the single rounding at the
    // residual is the BF16 wire's, and the partial sub-sum is added FIRST so it is order-independent (fp32 add
    // commutes) - the two cards swap own/peer, and a left-associative (base+own)+peer would round their residuals
    // differently wherever the fp32 intermediates straddle a bf16 midpoint.  Equal bits on both cards, equal to
    // the host model - on both payload transports, at the geometry bounds, and against a kind disagreement.
    {
        // (1) the device path: three rounds, equal to the host reference, equal bits on both cards
        const size_t nval = 640 * 4;   // a multiple of four (the fp32 vector width); 2560 values = 10 KiB of wire
        std::vector<float> m0(nval), m1(nval);
        std::vector<uint16_t> base(nval);
        for (size_t i = 0; i < nval; ++i) {
            m0[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            m1[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            base[i] = rn_bf16((rng() / float(rng.max())) * 8.0f - 4.0f);
        }
        std::vector<uint16_t> want(nval);
        for (size_t i = 0; i < nval; ++i)
            want[i] = rn_bf16(to_f(base[i]) + (m0[i] + m1[i]));   // base + (own + peer): the partial sub-sum is order-independent, one rounding at the residual
        float *d0, *d1;
        uint16_t *b0, *b1;
        cudaSetDevice(0);
        cudaMalloc(&d0, nval * 4);
        cudaMalloc(&b0, nval * 2);
        cudaMemcpy(d0, m0.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b0, base.data(), nval * 2, cudaMemcpyHostToDevice);
        cudaSetDevice(1);
        cudaMalloc(&d1, nval * 4);
        cudaMalloc(&b1, nval * 2);
        cudaMemcpy(d1, m1.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b1, base.data(), nval * 2, cudaMemcpyHostToDevice);
        bool ok = true;
        for (int round = 0; round < 3; ++round) {
            slot = (slot + 1) % kSlots;
            cudaSetDevice(1);
            ok = ok && mb.exchange_add_f32(1, slot, d1, b1, nval, s1, err);
            cudaSetDevice(0);
            ok = ok && mb.exchange_add_f32(0, slot, d0, b0, nval, s0, err);
            cudaStreamSynchronize(s1);
            cudaStreamSynchronize(s0);
            for (size_t i = 0; i < nval; ++i)
                want[i] = base[i] = rn_bf16(to_f(base[i]) + (m0[i] + m1[i]));
        }
        std::vector<uint16_t> r(nval);
        cudaSetDevice(0);
        cudaMemcpy(r.data(), b0, nval * 2, cudaMemcpyDeviceToHost);
        ok = ok && r == want;
        cudaSetDevice(1);
        cudaMemcpy(r.data(), b1, nval * 2, cudaMemcpyDeviceToHost);
        ok = ok && r == want;
        check(ok, "fp32-wire residual-add exchange over 3 rounds, equal bits on both cards, equal to the host model");

        // (2) the same exchange on a pinned open: both transports, both ranks the same load rule.  The partial and
        // residual buffers stay ALIVE across this open - freeing them after test (1) would be a use-after-free here
        // (the pinned exchange reads d1/d0 and writes b1/b0, and a cudaMemcpy off a freed pointer leaves a stale
        // runtime error behind that the NEXT test's launch check picks up as a false failure).
        {
            TpMailbox pin;
            if (!pin.open(0, 1, kSlots, kBytes, err, false)) {
                check(false, "the fp32-wire pinned mailbox opens: " + err);
            } else {
                check(!pin.device_payload(), "the fp32-wire pinned mailbox is the pinned path");
                slot = (slot + 1) % kSlots;
                cudaSetDevice(1);
                ok = pin.exchange_add_f32(1, slot, d1, b1, nval, s1, err);
                cudaSetDevice(0);
                ok = ok && pin.exchange_add_f32(0, slot, d0, b0, nval, s0, err);
                cudaStreamSynchronize(s1);
                cudaStreamSynchronize(s0);
                std::vector<uint16_t> wantp(nval);
                for (size_t i = 0; i < nval; ++i)
                    wantp[i] = rn_bf16(to_f(base[i]) + (m0[i] + m1[i]));   // base/b0 are the 3-round values; one more round
                std::vector<uint16_t> rp(nval);
                cudaSetDevice(0);
                cudaMemcpy(rp.data(), b0, nval * 2, cudaMemcpyDeviceToHost);
                ok = ok && rp == wantp;
                cudaSetDevice(1);
                cudaMemcpy(rp.data(), b1, nval * 2, cudaMemcpyDeviceToHost);
                ok = ok && rp == wantp;
                check(ok, "fp32-wire residual-add exchange on the pinned path, equal bits on both cards");
                pin.close();
            }
        }
        cudaSetDevice(0);
        cudaFree(d0);
        cudaFree(b0);
        cudaSetDevice(1);
        cudaFree(d1);
        cudaFree(b1);
    }

    // (3) a kind disagreement at an equal count: card 1 records the BF16 add (kind 1), card 0 calls the fp32 add
    // (kind 3) for the same n - card 0's call must refuse before it enqueues (n_agree), and the unpaired rank-1
    // kernel reports the hang.  Its own mailbox: the hang word is sticky.
    {
        TpMailbox km;
        if (!km.open(0, 1, 2, kBytes, err)) {
            check(false, "the fp32 kind-disagreement mailbox opens: " + err);
        } else {
            const size_t nval = 64 * 8;   // a multiple of both eight (BF16 add) and four (fp32 add)
            float *f1;
            uint16_t *g1, *g0;
            cudaSetDevice(1);
            cudaMalloc(&f1, nval * 4);
            cudaMalloc(&g1, nval * 2);
            cudaMemset(f1, 0, nval * 4);
            cudaMemset(g1, 0, nval * 2);
            cudaSetDevice(0);
            cudaMalloc(&g0, nval * 2);
            cudaMemset(g0, 0, nval * 2);
            cudaSetDevice(1);
            const bool ok1 = km.exchange_add_bf16(1, 0, f1, g1, nval, s1, err);   // records kind 1
            cudaSetDevice(0);
            const bool ok0 = km.exchange_add_f32(0, 0, nullptr, g0, nval, s0, err);   // kind 3: must refuse
            check(ok1 && !ok0 && err.find("disagree") != std::string::npos,
                  "an fp32 add against a BF16 add round is refused: " + err);
            cudaStreamSynchronize(s1);   // the unpaired rank-1 kernel spins out its budget (~2 s)
            cudaStreamSynchronize(s0);
            check(km.hang_reported(), "the kind-disagreement round reports the hang");
            cudaSetDevice(1);
            cudaFree(f1);
            cudaFree(g1);
            cudaSetDevice(0);
            cudaFree(g0);
            km.close();
        }
    }

    // (4) geometry bounds: a value count that is not a multiple of four, and a payload past the slot, are refused
    // before any enqueue (the argument checks run ahead of n_agree, so neither touches the pair's agreement state).
    {
        std::string e2;
        cudaSetDevice(0);
        const bool bad_n = !mb.exchange_add_f32(0, 0, nullptr, nullptr, 6 * 4 + 2, s0, e2);   // 26: not a multiple of four
        check(bad_n && e2.find("multiple of four") != std::string::npos, "an fp32 add's odd value count is refused: " + e2);
        const size_t n_over = mb.slot_bytes() / 4 + 8;   // payload past the slot (fp32 wire: n*4 bytes)
        const bool over = !mb.exchange_add_f32(0, 0, nullptr, nullptr, n_over, s0, e2);
        check(over && e2.find("out of range") != std::string::npos, "an fp32 add past the slot is refused: " + e2);
    }

    // (5) sizing: the widest fp32 exchange the slot carries (n = slot_bytes/4, exactly slot_bytes of wire) fits and
    // turns - the production full-chunk geometry on the fp32 wire.
    {
        const size_t nval = mb.slot_bytes() / 4;   // slot_bytes is a whole geometry unit, so this is a multiple of four
        std::vector<float> m0(nval), m1(nval);
        std::vector<uint16_t> base(nval);
        for (size_t i = 0; i < nval; ++i) {
            m0[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            m1[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            base[i] = rn_bf16((rng() / float(rng.max())) * 8.0f - 4.0f);
        }
        std::vector<uint16_t> want(nval);
        for (size_t i = 0; i < nval; ++i)
            want[i] = rn_bf16(to_f(base[i]) + (m0[i] + m1[i]));
        float *d0, *d1;
        uint16_t *b0, *b1;
        cudaSetDevice(0);
        cudaMalloc(&d0, nval * 4);
        cudaMalloc(&b0, nval * 2);
        cudaMemcpy(d0, m0.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b0, base.data(), nval * 2, cudaMemcpyHostToDevice);
        cudaSetDevice(1);
        cudaMalloc(&d1, nval * 4);
        cudaMalloc(&b1, nval * 2);
        cudaMemcpy(d1, m1.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b1, base.data(), nval * 2, cudaMemcpyHostToDevice);
        slot = (slot + 1) % kSlots;
        bool ok = true;
        cudaSetDevice(1);
        ok = ok && mb.exchange_add_f32(1, slot, d1, b1, nval, s1, err);
        cudaSetDevice(0);
        ok = ok && mb.exchange_add_f32(0, slot, d0, b0, nval, s0, err);
        cudaStreamSynchronize(s1);
        cudaStreamSynchronize(s0);
        std::vector<uint16_t> r(nval);
        cudaSetDevice(0);
        cudaMemcpy(r.data(), b0, nval * 2, cudaMemcpyDeviceToHost);
        ok = ok && r == want;
        cudaSetDevice(1);
        cudaMemcpy(r.data(), b1, nval * 2, cudaMemcpyDeviceToHost);
        ok = ok && r == want;
        check(ok, "a full-geometry fp32-wire add (slot_bytes of wire) fits and keeps equal bits on both cards");
        cudaSetDevice(0);
        cudaFree(d0);
        cudaFree(b0);
        cudaSetDevice(1);
        cudaFree(d1);
        cudaFree(b1);
    }

    // the FP32 sum (exact): with and without the BF16 side output
    {
        const size_t nval = 1024 * 4;
        std::vector<float> f0(nval), f1(nval);
        for (size_t i = 0; i < nval; ++i) {
            f0[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            f1[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
        }
        std::vector<float> want(nval);
        std::vector<uint16_t> want16(nval), got16(nval);
        for (size_t i = 0; i < nval; ++i) {
            want[i] = f0[i] + f1[i];
            want16[i] = rn_bf16(want[i]);
        }
        float *d0, *d1;
        uint16_t *o0, *o1;
        cudaSetDevice(0);
        cudaMalloc(&d0, nval * 4);
        cudaMalloc(&o0, nval * 2);
        cudaMemcpy(d0, f0.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaSetDevice(1);
        cudaMalloc(&d1, nval * 4);
        cudaMalloc(&o1, nval * 2);
        cudaMemcpy(d1, f1.data(), nval * 4, cudaMemcpyHostToDevice);
        slot = (slot + 1) % kSlots;
        bool ok = true;
        cudaSetDevice(1);
        ok = ok && mb.exchange_f32(1, slot, d1, o1, nval, s1, err);
        cudaSetDevice(0);
        ok = ok && mb.exchange_f32(0, slot, d0, o0, nval, s0, err);
        cudaStreamSynchronize(s1);
        cudaStreamSynchronize(s0);
        std::vector<float> r(nval);
        cudaSetDevice(0);
        cudaMemcpy(r.data(), d0, nval * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got16.data(), o0, nval * 2, cudaMemcpyDeviceToHost);
        ok = ok && r == want && got16 == want16;
        cudaSetDevice(1);
        cudaMemcpy(r.data(), d1, nval * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got16.data(), o1, nval * 2, cudaMemcpyDeviceToHost);
        ok = ok && r == want && got16 == want16;
        check(ok, "fp32 sum exchange with BF16 output, exact on both cards");
        cudaSetDevice(0);
        cudaFree(d0);
        cudaFree(o0);
        cudaSetDevice(1);
        cudaFree(d1);
        cudaFree(o1);
    }

    // CUDA graph capture: four chained exchanges of alternating slots, captured rank 1 first (the drivers'
    // order: the deep card's graph exists before the other's enqueue), replayed twice, launched rank 1 first.
    {
        const size_t nbf = 640 * 8;
        std::vector<uint16_t> h0(nbf), h1(nbf);
        for (size_t i = 0; i < nbf; ++i) {
            h0[i] = rn_bf16((rng() / float(rng.max())) * 4.0f - 2.0f);
            h1[i] = rn_bf16((rng() / float(rng.max())) * 4.0f - 2.0f);
        }
        std::vector<uint16_t> a = h0, b = h1;
        uint16_t *p0, *p1;
        cudaSetDevice(0);
        cudaMalloc(&p0, nbf * 2);
        cudaMemcpy(p0, h0.data(), nbf * 2, cudaMemcpyHostToDevice);
        cudaSetDevice(1);
        cudaMalloc(&p1, nbf * 2);
        cudaMemcpy(p1, h1.data(), nbf * 2, cudaMemcpyHostToDevice);
        cudaGraphExec_t g0 = nullptr, g1 = nullptr;
        bool ok = true;
        cudaGraph_t gr;
        cudaSetDevice(1);
        ok = ok && cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed) == cudaSuccess;
        for (int k = 0; k < 4; ++k)
            ok = ok && mb.exchange_bf16(1, size_t(k), p1, nbf * 2, s1, err);
        ok = ok && cudaStreamEndCapture(s1, &gr) == cudaSuccess && cudaGraphInstantiate(&g1, gr, 0) == cudaSuccess;
        cudaGraphDestroy(gr);
        cudaSetDevice(0);
        ok = ok && cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed) == cudaSuccess;
        for (int k = 0; k < 4; ++k)
            ok = ok && mb.exchange_bf16(0, size_t(k), p0, nbf * 2, s0, err);
        ok = ok && cudaStreamEndCapture(s0, &gr) == cudaSuccess && cudaGraphInstantiate(&g0, gr, 0) == cudaSuccess;
        cudaGraphDestroy(gr);
        for (int replay = 0; replay < 2 && ok; ++replay) {
            cudaSetDevice(1);
            ok = ok && cudaGraphLaunch(g1, s1) == cudaSuccess;
            cudaSetDevice(0);
            ok = ok && cudaGraphLaunch(g0, s0) == cudaSuccess;
            cudaSetDevice(1);
            cudaStreamSynchronize(s1);
            cudaSetDevice(0);
            cudaStreamSynchronize(s0);
            for (int k = 0; k < 4; ++k)
                for (size_t i = 0; i < nbf; ++i) a[i] = b[i] = rn_bf16(to_f(a[i]) + to_f(b[i]));
        }
        std::vector<uint16_t> r0(nbf), r1(nbf);
        cudaSetDevice(0);
        cudaMemcpy(r0.data(), p0, nbf * 2, cudaMemcpyDeviceToHost);
        cudaSetDevice(1);
        cudaMemcpy(r1.data(), p1, nbf * 2, cudaMemcpyDeviceToHost);
        ok = ok && r0 == a && r1 == b && r0 == r1;
        check(ok, "four captured exchanges replayed twice keep equal bits on both cards");
        cudaGraphExecDestroy(g0);
        cudaGraphExecDestroy(g1);
        cudaSetDevice(0);
        cudaFree(p0);
        cudaSetDevice(1);
        cudaFree(p1);
    }

    // latency and bandwidth: median over consecutive exchanges at the biggest useful payloads.  Both paths, so a
    // device-payload mailbox can be priced against the pinned one it replaces.
    for (int path = 0; path < 2; ++path) {
        const bool device = path == 0;
        TpMailbox* mbp = device ? &mb : nullptr;
        TpMailbox pin;
        if (!device) {
            if (!pin.open(0, 1, 16, kBytes, err, false)) { check(false, "the pinned latency mailbox opens: " + err); break; }
            mbp = &pin;
        }
        TpMailbox& m = *mbp;
        const std::vector<std::pair<size_t, double>> bounds = {{40960, 200.0}, {163840, 400.0}, {1048576, 3000.0}};
        for (auto [bytes, us_bound] : bounds) {
            const size_t nbf = bytes / 2;
            uint16_t *p0, *p1;
            cudaSetDevice(0);
            cudaMalloc(&p0, bytes);
            cudaMemset(p0, 0x3f, bytes);
            cudaSetDevice(1);
            cudaMalloc(&p1, bytes);
            cudaMemset(p1, 0x3f, bytes);
            std::vector<double> times;
            for (int k = 0; k < 24; ++k) {
                slot = (slot + 1) % kSlots;
                cudaSetDevice(1);
                m.exchange_bf16(1, slot, p1, bytes, s1, err);
                auto t0 = std::chrono::steady_clock::now();
                cudaSetDevice(0);
                m.exchange_bf16(0, slot, p0, bytes, s0, err);
                cudaStreamSynchronize(s0);
                cudaStreamSynchronize(s1);
                times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            const double med = median(times);
            std::printf("note: %s exchange of %zu B: median %.1f us (%.2f GB/s per card)\n", path_name(device), bytes,
                        med, bytes / med / 1000.0);
            check(med < us_bound, std::string(path_name(device)) + ": exchange of " + std::to_string(bytes) + " B under the bound");
            cudaSetDevice(0);
            cudaFree(p0);
            cudaSetDevice(1);
            cudaFree(p1);
        }
        if (!device) pin.close();
    }

    // geometry disagreement: rank 1 says one payload size, rank 0 another - rank 0's call must refuse before
    // it enqueues (n_agree), and the unpaired rank-1 kernel reports the hang once its spin budget runs out.
    // Its own mailbox: the hang word is sticky, and the sections above must keep turning.
    {
        TpMailbox bad;
        if (!bad.open(0, 1, 2, kBytes, err)) {
            check(false, "the disagreement mailbox opens: " + err);
        } else {
            const size_t na = 64 * 8, nb = 640 * 8;
            uint16_t *pa, *pb;
            cudaSetDevice(1);
            cudaMalloc(&pa, na * 2);
            cudaMemset(pa, 0, na * 2);
            cudaSetDevice(0);
            cudaMalloc(&pb, nb * 2);
            cudaMemset(pb, 0, nb * 2);
            cudaSetDevice(1);
            const bool ok1 = bad.exchange_bf16(1, 0, pa, na * 2, s1, err);
            cudaSetDevice(0);
            const bool ok0 = bad.exchange_bf16(0, 0, pb, nb * 2, s0, err);
            check(ok1 && !ok0 && err.find("disagree") != std::string::npos,
                  "a round whose cards disagree on the payload is refused: " + err);
            cudaStreamSynchronize(s1);   // the unpaired rank-1 kernel spins out its budget (~2 s)
            cudaStreamSynchronize(s0);
            check(bad.hang_reported(), "the unpaired round reports the hang");
            cudaSetDevice(1);
            cudaFree(pa);
            cudaSetDevice(0);
            cudaFree(pb);
            bad.close();
        }
    }

    // lost peer: one card's exchange alone must give up and set the hang word (a fresh mailbox: the word is
    // sticky, and a slot the pair already used would carry its geometry).
    {
        TpMailbox lost;
        if (!lost.open(0, 1, 1, kBytes, err)) {
            check(false, "the lost-peer mailbox opens: " + err);
        } else {
            const size_t nbf = 64 * 8;
            uint16_t* p0;
            cudaSetDevice(0);
            cudaMalloc(&p0, nbf * 2);
            cudaMemset(p0, 0, nbf * 2);
            const auto t0 = std::chrono::steady_clock::now();
            lost.exchange_bf16(0, 0, p0, nbf * 2, s0, err);
            cudaStreamSynchronize(s0);
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            check(lost.hang_reported(), "a peerless exchange reports the hang");
            check(secs < 30.0, "the peerless exchange gave up promptly");
            std::printf("note: peerless exchange gave up after %.2f s\n", secs);
            cudaFree(p0);
            lost.close();
        }
    }

    cudaStreamDestroy(s0);
    cudaStreamDestroy(s1);
    mb.close();

    // the split form (begin publishes, finish combines) must give the same bits as the one-call exchange,
    // including with work queued between the two halves
    {
        const size_t nval = 640 * 8;
        std::vector<float> m0(nval), m1(nval);
        std::vector<uint16_t> base(nval);
        for (size_t i = 0; i < nval; ++i) {
            m0[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            m1[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            base[i] = rn_bf16((rng() / float(rng.max())) * 8.0f - 4.0f);
        }
        std::vector<uint16_t> want(nval);
        for (size_t i = 0; i < nval; ++i)
            want[i] = rn_bf16(to_f(base[i]) + to_f(rn_bf16(m0[i])) + to_f(rn_bf16(m1[i])));
        float *d0, *d1, *scratch0, *scratch1;
        uint16_t *b0, *b1;
        cudaSetDevice(0);
        cudaMalloc(&d0, nval * 4);
        cudaMalloc(&b0, nval * 2);
        cudaMalloc(&scratch0, 1 << 20);
        cudaMemcpy(d0, m0.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b0, base.data(), nval * 2, cudaMemcpyHostToDevice);
        cudaSetDevice(1);
        cudaMalloc(&d1, nval * 4);
        cudaMalloc(&b1, nval * 2);
        cudaMalloc(&scratch1, 1 << 20);
        cudaMemcpy(d1, m1.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b1, base.data(), nval * 2, cudaMemcpyHostToDevice);
        bool ok = true;
        TpMailbox sp;
        if (!sp.open(0, 1, kSlots, kBytes, err)) { check(false, "the split mailbox opens: " + err); }
        cudaStream_t t0, t1;
        cudaSetDevice(0); cudaStreamCreate(&t0);
        cudaSetDevice(1); cudaStreamCreate(&t1);
        for (int round = 0; round < 4 && ok; ++round) {
            slot = (slot + 1) % kSlots;
            cudaSetDevice(1);
            ok = ok && sp.exchange_add_bf16_begin(1, slot, d1, nval, t1, err);
            cudaSetDevice(0);
            ok = ok && sp.exchange_add_bf16_begin(0, slot, d0, nval, t0, err);
            // work between the halves: a real kernel on each card, so the combine cannot rely on the publish
            // kernel still holding the GPU
            for (int k = 0; k < 8; ++k) {
                cudaSetDevice(0);
                ok = ok && cudaMemsetAsync(scratch0, k, 1 << 20, t0) == cudaSuccess;
                cudaSetDevice(1);
                ok = ok && cudaMemsetAsync(scratch1, k, 1 << 20, t1) == cudaSuccess;
            }
            cudaSetDevice(1);
            ok = ok && sp.exchange_add_bf16_finish(1, slot, b1, nval, t1, err);
            cudaSetDevice(0);
            ok = ok && sp.exchange_add_bf16_finish(0, slot, b0, nval, t0, err);
            cudaStreamSynchronize(t1);
            cudaStreamSynchronize(t0);
            for (size_t i = 0; i < nval; ++i)
                want[i] = base[i] = rn_bf16(to_f(base[i]) + to_f(rn_bf16(m0[i])) + to_f(rn_bf16(m1[i])));
        }
        std::vector<uint16_t> r(nval);
        cudaSetDevice(0);
        cudaMemcpy(r.data(), b0, nval * 2, cudaMemcpyDeviceToHost);
        ok = ok && r == want;
        cudaSetDevice(1);
        cudaMemcpy(r.data(), b1, nval * 2, cudaMemcpyDeviceToHost);
        ok = ok && r == want;
        if (!ok) {
            std::printf("  split err: %s\n", err.c_str());
            size_t bad = 0;
            for (size_t i = 0; i < nval; ++i) if (r[i] != want[i]) ++bad;
            std::printf("  split: %zu of %zu values wrong (r==want %d)\n", bad, nval, (int) (r == want));
        }
        check(ok, "split exchange over 4 rounds with work between, equal bits on both cards");
        cudaSetDevice(0);
        cudaFree(d0);
        cudaFree(b0);
        cudaFree(scratch0);
        cudaSetDevice(1);
        cudaFree(d1);
        cudaFree(b1);
        cudaFree(scratch1);
        cudaStreamDestroy(t0);
        cudaStreamDestroy(t1);
        sp.close();
    }

    // the engine's lane pattern at a capped-grid geometry: begin on each card's MAIN stream, finish on its
    // SIDE stream between event gates (record at the enqueue point of each dependent wait), and real work on
    // the main streams beside the pull. 512 lanes at BASALT_TP_GRID_BPSM=4 means every warp grid-strides
    // several lanes on both halves of the split. Same bits as the one-call exchange.
    {
        const size_t nval = 65536 * 8;   // a 1 MiB BF16 payload: 512 lanes, capped grid
        std::vector<float> m0(nval), m1(nval);
        std::vector<uint16_t> base(nval);
        for (size_t i = 0; i < nval; ++i) {
            m0[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            m1[i] = (rng() / float(rng.max())) * 4.0f - 2.0f;
            base[i] = rn_bf16((rng() / float(rng.max())) * 8.0f - 4.0f);
        }
        std::vector<uint16_t> want(nval);
        for (size_t i = 0; i < nval; ++i)
            want[i] = rn_bf16(to_f(base[i]) + to_f(rn_bf16(m0[i])) + to_f(rn_bf16(m1[i])));
        float *d0, *d1;
        uint16_t *b0, *b1;
        cudaSetDevice(0);
        cudaMalloc(&d0, nval * 4);
        cudaMalloc(&b0, nval * 2);
        cudaMemcpy(d0, m0.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b0, base.data(), nval * 2, cudaMemcpyHostToDevice);
        cudaSetDevice(1);
        cudaMalloc(&d1, nval * 4);
        cudaMalloc(&b1, nval * 2);
        cudaMemcpy(d1, m1.data(), nval * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(b1, base.data(), nval * 2, cudaMemcpyHostToDevice);
        bool ok = true;
        TpMailbox sp;
        if (!sp.open(0, 1, kSlots, kBytes, err)) {
            check(false, "the lane-pattern mailbox opens: " + err);
        } else {
            cudaStream_t q0, q1, sd0, sd1;
            cudaSetDevice(0);
            cudaStreamCreate(&q0);
            cudaStreamCreate(&sd0);
            cudaSetDevice(1);
            cudaStreamCreate(&q1);
            cudaStreamCreate(&sd1);
            cudaEvent_t pub[2], fin[2];
            // an event lives in one card's context: create (and record) rank r's on device r, as the engine's
            // init_state does under OnDevice - a cross-context event here would fail exactly like the pair law says
            for (int r = 0; r < 2; ++r) {
                cudaSetDevice(r);
                ok = ok && cudaEventCreateWithFlags(&pub[r], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&fin[r], cudaEventDisableTiming) == cudaSuccess;
            }
            for (int round = 0; round < 4 && ok; ++round) {
                slot = (slot + 1) % kSlots;
                // rank 1 first, as the pair's drivers do: publish, fork its card's side lane...
                cudaSetDevice(1);
                ok = ok && sp.exchange_add_bf16_begin(1, slot, d1, nval, q1, err);
                ok = ok && cudaEventRecord(pub[1], q1) == cudaSuccess &&
                     cudaStreamWaitEvent(sd1, pub[1], 0) == cudaSuccess;
                cudaSetDevice(0);
                ok = ok && sp.exchange_add_bf16_begin(0, slot, d0, nval, q0, err);
                ok = ok && cudaEventRecord(pub[0], q0) == cudaSuccess &&
                     cudaStreamWaitEvent(sd0, pub[0], 0) == cudaSuccess;
                // ... combine on the side lanes, each main stream gated where it next reads the rows
                cudaSetDevice(1);
                ok = ok && sp.exchange_add_bf16_finish(1, slot, b1, nval, sd1, err);
                ok = ok && cudaEventRecord(fin[1], sd1) == cudaSuccess &&
                     cudaStreamWaitEvent(q1, fin[1], 0) == cudaSuccess;
                cudaSetDevice(0);
                ok = ok && sp.exchange_add_bf16_finish(0, slot, b0, nval, sd0, err);
                ok = ok && cudaEventRecord(fin[0], sd0) == cudaSuccess &&
                     cudaStreamWaitEvent(q0, fin[0], 0) == cudaSuccess;
                cudaSetDevice(1);
                ok = ok && cudaStreamSynchronize(q1) == cudaSuccess;
                cudaSetDevice(0);
                ok = ok && cudaStreamSynchronize(q0) == cudaSuccess;
                for (size_t i = 0; i < nval; ++i)
                    want[i] = base[i] = rn_bf16(to_f(base[i]) + to_f(rn_bf16(m0[i])) + to_f(rn_bf16(m1[i])));
            }
            std::vector<uint16_t> r(nval);
            cudaSetDevice(0);
            cudaMemcpy(r.data(), b0, nval * 2, cudaMemcpyDeviceToHost);
            ok = ok && r == want;
            cudaSetDevice(1);
            cudaMemcpy(r.data(), b1, nval * 2, cudaMemcpyDeviceToHost);
            ok = ok && r == want;
            if (!ok) {
                std::printf("  lane err: %s\n", err.c_str());
                size_t bad = 0;
                for (size_t i = 0; i < nval; ++i)
                    if (r[i] != want[i]) ++bad;
                std::printf("  lane: %zu of %zu values wrong\n", bad, nval);
            }
            check(ok, "split exchange across side streams at a capped grid, equal bits on both cards");
            for (int i = 0; i < 2; ++i) {
                cudaEventDestroy(pub[i]);
                cudaEventDestroy(fin[i]);
            }
            cudaSetDevice(0);
            cudaStreamDestroy(q0);
            cudaStreamDestroy(sd0);
            cudaSetDevice(1);
            cudaStreamDestroy(q1);
            cudaStreamDestroy(sd1);
            cudaSetDevice(0);
            cudaFree(d0);
            cudaFree(b0);
            cudaSetDevice(1);
            cudaFree(d1);
            cudaFree(b1);
            cudaSetDevice(0);
            sp.close();
        }
    }

    // the pinned path, on the same shapes: both paths must give the same bits, and the fallback must still open
    {
        TpMailbox pin;
        if (!pin.open(0, 1, 16, kBytes, err, false)) {
            check(false, "the pinned mailbox opens: " + err);
        } else {
            check(!pin.device_payload(), "want_device=false gives the pinned path");
            cudaStream_t q0, q1;   // fresh streams: the device path's open/close moved the current device around
            cudaSetDevice(0);
            cudaStreamCreate(&q0);
            cudaSetDevice(1);
            cudaStreamCreate(&q1);
            const size_t nbf = 640 * 8;
            std::vector<uint16_t> h0(nbf), h1(nbf);
            for (size_t i = 0; i < nbf; ++i) {
                h0[i] = rn_bf16((rng() / float(rng.max())) * 4.0f - 2.0f);
                h1[i] = rn_bf16((rng() / float(rng.max())) * 4.0f - 2.0f);
            }
            std::vector<uint16_t> a = h0, b = h1;
            uint16_t *p0, *p1;
            cudaSetDevice(0);
            cudaMalloc(&p0, nbf * 2);
            cudaMemcpy(p0, h0.data(), nbf * 2, cudaMemcpyHostToDevice);
            cudaSetDevice(1);
            cudaMalloc(&p1, nbf * 2);
            cudaMemcpy(p1, h1.data(), nbf * 2, cudaMemcpyHostToDevice);
            bool ok = true;
            for (int round = 0; round < 4 && ok; ++round) {
                slot = (slot + 1) % kSlots;
                cudaSetDevice(1);
                ok = ok && pin.exchange_bf16(1, slot, p1, nbf * 2, q1, err);
                cudaSetDevice(0);
                ok = ok && pin.exchange_bf16(0, slot, p0, nbf * 2, q0, err);
                cudaStreamSynchronize(q1);
                cudaStreamSynchronize(q0);
                for (size_t i = 0; i < nbf; ++i) {
                    const uint16_t s = rn_bf16(to_f(a[i]) + to_f(b[i]));
                    a[i] = b[i] = s;
                }
            }
            std::vector<uint16_t> r0(nbf), r1(nbf);
            cudaSetDevice(0);
            cudaMemcpy(r0.data(), p0, nbf * 2, cudaMemcpyDeviceToHost);
            cudaSetDevice(1);
            cudaMemcpy(r1.data(), p1, nbf * 2, cudaMemcpyDeviceToHost);
            ok = ok && r0 == a && r1 == b && r0 == r1;
            check(ok, "pinned path: bf16 sum exchange of 10 KiB over 4 rounds");
            cudaSetDevice(0);
            cudaFree(p0);
            cudaSetDevice(1);
            cudaFree(p1);
            cudaStreamDestroy(q0);
            cudaStreamDestroy(q1);
            pin.close();
        }
    }

    std::printf("%s: %d failures\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
