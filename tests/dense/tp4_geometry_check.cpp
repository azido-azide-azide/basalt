// tests/dense/tp4_geometry_check.cpp - tp=4 geometry re-verification for the 27B (qwen35) shape (host only).
//
// The issue-#409 reply claims "27B passes all tp=4 sharding checks except the GDN width constant".
// dense::tp::check() short-circuits on tp != 2 BEFORE its divisibility lines, so this harness produces the
// live verdict the reply quotes:
//   - it calls the engine's own check() and rank_plan() (src/dense/tp.cpp, compiled straight into this
//     target - no library, no GPU) at tp=2 (expected pass) and tp=4 (expected gate refusal);
//   - it evaluates check()'s check matrix at tp=4 with per-card = n/4 arithmetic.  check()'s divisibility
//     lines are tp-generic (field % tp), but its per-card lines hardcode half() = n/2 - so check() itself
//     cannot render a tp=4 verdict even with its tp != 2 line lifted (it would read the per-card GDN value
//     count as 24 instead of 12 and pass the width gate falsely).  Each tp=4 row below mirrors tp.cpp's own
//     check wording and is evaluated here against the real Geometry;
//   - it evaluates the GDN gating projection's width gate (src/kernels/cuda/dense_ops.cu, gdn_gating_proj)
//     explicitly at the tp=4 per-card value-head count HV=12, against the kernel's width set {48, 32, 24}
//     and check()'s stricter mirror of it {48, 24}.
//
// The expected verdict is asserted: every check passes at tp=4 except the GDN width constant.  Any other
// result prints the deviation and exits non-zero - the harness IS the gate.  Geometry constants are the
// ones tests/dense/tp_plan_test.cpp's geom27b() encodes (reused, not re-derived from the pack).
#include "basalt/dense/tp.hpp"

#include <cstdio>
#include <string>

using namespace basalt;
using dense::Geometry;
using dense::Mixer;

namespace {

// the 27B shape, exactly as tests/dense/tp_plan_test.cpp's geom27b() encodes it
Geometry geom27b() {
    Geometry g;
    g.n_layers = 64;
    g.n_embd = 5120;
    g.n_ff = 17408;
    g.n_vocab = 248320;
    g.n_head = 24;
    g.n_kv = 4;
    g.head_dim = 256;
    g.rope.rot = 64;
    g.rope.theta = 1e7f;
    g.gdn_state = 128;
    g.gdn_k_heads = 16;
    g.gdn_v_heads = 48;
    g.gdn_conv = 4;
    g.context_length = 262144;
    for (int il = 0; il < g.n_layers; ++il) g.kinds.push_back((il + 1) % 4 == 0 ? Mixer::Attention : Mixer::Gdn);
    return g;
}

int deviations = 0;
void expect(bool cond, const std::string& what) {
    if (!cond) {
        std::printf("DEVIATION: %s\n", what.c_str());
        ++deviations;
    }
}

struct Row {
    int n;
    std::string engine_wording;   // tp.cpp check()'s own message for this check
    std::string detail;           // the arithmetic, with values
    bool pass;
};

}  // namespace

int main() {
    const Geometry g = geom27b();
    const int tp = 4;
    const auto pc = [](int n) { return n / tp; };   // per-card at tp=4 (check()'s half() hardcodes /2)

    std::printf("=== tp=4 geometry re-verification - 27B (qwen35) shape ===\n");
    std::printf("geometry (tests/dense/tp_plan_test.cpp geom27b): 64 layers, n_head=%d n_kv=%d head_dim=%d, "
                "n_ff=%d, gdn_k_heads=%d gdn_v_heads=%d gdn_state=%d\n",
                g.n_head, g.n_kv, g.head_dim, g.n_ff, g.gdn_k_heads, g.gdn_v_heads, g.gdn_state);
    std::printf("\n--- live engine checks (dense::tp::check / rank_plan, src/dense/tp.cpp) ---\n");

    // (a) the engine's own check(): passes at tp=2, short-circuits at tp=4
    const std::string c2 = dense::tp::check(g, 2);
    const std::string c4 = dense::tp::check(g, tp);
    std::printf("check(geom, 2)  -> %s\n", c2.empty() ? "PASS (empty string)" : ("REFUSED: " + c2).c_str());
    std::printf("check(geom, 4)  -> %s\n", c4.empty() ? "PASS (empty string)" : ("gate: \"" + c4 + "\"").c_str());
    expect(c2.empty(), "check(geom, 2) should pass");
    expect(!c4.empty(), "check(geom, 4) should short-circuit on the tp != 2 gate");

    // (b) rank_plan(): the live per-card geometry at tp=2, and the gated refusal at tp=4
    std::string err;
    const dense::tp::RankPlan p0 = dense::tp::rank_plan(g, 2, 0, err);
    expect(err.empty(), "rank_plan(geom, 2, 0) should succeed");
    std::printf("rank_plan(geom, 2, 0) -> per-card %dq/%dkv heads, FF %d, GDN %dk/%dv  [live]\n", p0.geom.n_head,
                p0.geom.n_kv, p0.geom.n_ff, p0.geom.gdn_k_heads, p0.geom.gdn_v_heads);
    err.clear();
    const dense::tp::RankPlan q0 = dense::tp::rank_plan(g, tp, 0, err);
    std::printf("rank_plan(geom, 4, 0) -> %s  [the gate also guards the plan path]\n",
                err.empty() ? "SUCCEEDED (unexpected)" : ("err: \"" + err + "\"").c_str());
    expect(!err.empty(), "rank_plan(geom, 4, 0) should refuse at the gate");
    (void) q0;

    // (c) the tp=4 check matrix: check()'s own order and wording, per-card = n/4
    std::printf("\n--- tp=4 check matrix (per-card = n/4; the divisibility lines are tp-generic in check(), "
                "the per-card lines evaluated at /4) ---\n");
    Row rows[] = {
        {1, "query heads must divide the cards", std::to_string(g.n_head) + " % " + std::to_string(tp) + " = " +
                                                     std::to_string(g.n_head % tp), g.n_head % tp == 0},
        {2, "key-value heads must divide the cards", std::to_string(g.n_kv) + " % " + std::to_string(tp) + " = " +
                                                         std::to_string(g.n_kv % tp), g.n_kv % tp == 0},
        {3, "the per-card head grouping would not be whole",
         "(" + std::to_string(g.n_head) + "/" + std::to_string(tp) + ") % (" + std::to_string(g.n_kv) + "/" +
             std::to_string(tp) + ") = " + std::to_string(pc(g.n_head)) + " % " + std::to_string(pc(g.n_kv)) + " = " +
             std::to_string(pc(g.n_head) % pc(g.n_kv)), pc(g.n_head) % pc(g.n_kv) == 0},
        {4, "the per-card head grouping exceeds 8",
         "(" + std::to_string(g.n_head) + "/" + std::to_string(tp) + ") / (" + std::to_string(g.n_kv) + "/" +
             std::to_string(tp) + ") = " + std::to_string(pc(g.n_head) / pc(g.n_kv)) + " (<= 8)",
         pc(g.n_head) / pc(g.n_kv) <= 8},
        {5, "GDN head counts must be positive", "gdn_k_heads=" + std::to_string(g.gdn_k_heads) +
                                                    ", gdn_v_heads=" + std::to_string(g.gdn_v_heads),
         g.gdn_k_heads > 0 && g.gdn_v_heads > 0},
        {6, "GDN key heads must divide the cards", std::to_string(g.gdn_k_heads) + " % " + std::to_string(tp) + " = " +
                                                       std::to_string(g.gdn_k_heads % tp), g.gdn_k_heads % tp == 0},
        {7, "GDN value heads must divide the cards", std::to_string(g.gdn_v_heads) + " % " + std::to_string(tp) + " = " +
                                                         std::to_string(g.gdn_v_heads % tp), g.gdn_v_heads % tp == 0},
        {8, "the per-card GDN value grouping would not be whole",
         "(" + std::to_string(g.gdn_v_heads) + "/" + std::to_string(tp) + ") % (" + std::to_string(g.gdn_k_heads) +
             "/" + std::to_string(tp) + ") = " + std::to_string(pc(g.gdn_v_heads)) + " % " +
             std::to_string(pc(g.gdn_k_heads)) + " = " + std::to_string(pc(g.gdn_v_heads) % pc(g.gdn_k_heads)),
         pc(g.gdn_v_heads) % pc(g.gdn_k_heads) == 0},
        {9, "the per-card GDN value heads must be 24 or 48 (the gating projection's widths, dense_ops.cu's "
            "gdn_gating_proj)",
         "per-card GDN value heads = " + std::to_string(g.gdn_v_heads) + "/" + std::to_string(tp) + " = " +
             std::to_string(pc(g.gdn_v_heads)) + "; allowed {24, 48} (check()) / {24, 32, 48} (kernel)",
         pc(g.gdn_v_heads) == 24 || pc(g.gdn_v_heads) == 48},
        {10, "the FFN's per-card units must be whole 256-value blocks",
         std::to_string(g.n_ff) + " % " + std::to_string(tp) + " = " + std::to_string(g.n_ff % tp) + "; " +
             std::to_string(pc(g.n_ff)) + " % 256 = " + std::to_string(pc(g.n_ff) % 256),
         g.n_ff % tp == 0 && pc(g.n_ff) % 256 == 0},
        {11, "the per-card k/v rows must be whole NVFP4 row tiles",
         "(" + std::to_string(g.n_kv) + "/" + std::to_string(tp) + ") * " + std::to_string(g.head_dim) + " = " +
             std::to_string(pc(g.n_kv) * g.head_dim) + "; % 128 = " + std::to_string(pc(g.n_kv) * g.head_dim % 128),
         pc(g.n_kv) * g.head_dim % 128 == 0},
    };
    int npass = 0;
    std::string first_fail;
    for (const Row& r : rows) {
        std::printf("  [%2d] %s: %s -> %s\n", r.n, r.pass ? "PASS" : "FAIL", r.detail.c_str(),
                    r.engine_wording.c_str());
        if (r.pass) ++npass;
        else if (first_fail.empty()) first_fail = r.engine_wording;
    }

    // (d) the GDN gating projection's width gate, evaluated explicitly at the tp=4 per-card HV
    const int64_t HV = pc(g.gdn_v_heads);
    const bool kernel_refuses = (HV != 48 && HV != 32 && HV != 24);   // dense_ops.cu gdn_gating_proj's predicate
    const bool check_refuses = (HV != 48 && HV != 24);                // check()'s stricter mirror of it
    std::printf("\n--- GDN width gate at the tp=4 per-card value-head count HV=%lld ---\n", (long long) HV);
    std::printf("src/kernels/cuda/dense_ops.cu gdn_gating_proj: (HV != 48 && HV != 32 && HV != 24) -> %s "
                "(kernel templates: 24/32/48 only; refusal logs + exit(1))\n",
                kernel_refuses ? "HV=12 REFUSES" : "HV passes");
    std::printf("src/dense/tp.cpp check() mirror: per-card GDN value heads must be 24 or 48 -> %s\n",
                check_refuses ? "HV=12 REFUSES" : "HV passes");
    expect(kernel_refuses, "the kernel gate should refuse HV=12");
    expect(check_refuses, "check()'s width mirror should refuse HV=12");
    expect(rows[8].n == 9 && !rows[8].pass, "the width-constant row should be the matrix's failure");

    // (e) the projected per-card geometry at tp=4 (rank_plan's arithmetic; the plan path itself stays gated)
    std::printf("\n--- projected per-card geometry at tp=4 (rank_plan's arithmetic; the plan path stays gated) ---\n");
    std::printf("per card: %dq/%dkv heads, FF %d, GDN %dk/%dv, head_dim %d, state %d; GDN slice k0 = rank*%d, "
                "nk = %d, rep = %d, value heads/card = %d\n",
                pc(g.n_head), pc(g.n_kv), pc(g.n_ff), pc(g.gdn_k_heads), pc(g.gdn_v_heads), g.head_dim, g.gdn_state,
                pc(g.gdn_k_heads), pc(g.gdn_k_heads), g.gdn_v_heads / g.gdn_k_heads,
                pc(g.gdn_k_heads) * (g.gdn_v_heads / g.gdn_k_heads));

    // verdict
    std::printf("\n--- verdict ---\n");
    const int nfail = (int) (sizeof(rows) / sizeof(rows[0])) - npass;
    std::printf("%d/%d tp=4 checks pass; failures: %s\n", npass, (int) (sizeof(rows) / sizeof(rows[0])),
                nfail ? first_fail.c_str() : "none");
    if (deviations == 0 && nfail == 1 && !first_fail.empty() &&
        first_fail.find("per-card GDN value heads must be 24 or 48") != std::string::npos) {
        std::printf("VERIFIED: 27B passes all tp=4 sharding checks except the GDN width constant "
                    "(per-card HV=%lld is not a width the gating projection is templated for).\n",
                    (long long) HV);
        return 0;
    }
    std::printf("VERDICT DEVIATES from the expected pattern - investigate before quoting.\n");
    return 1;
}