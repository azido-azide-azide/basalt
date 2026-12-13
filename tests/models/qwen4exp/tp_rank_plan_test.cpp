// tests/models/qwen4exp/tp_rank_plan_test.cpp - the MoE-TP card plan, host only: the checks accept the real
// geometry and refuse the broken ones, the two cards' ROW runs partition every sliced axis exactly once at
// whole-block head boundaries, the ONLY column-slicing role is the shared expert's down (Leon's correction 2),
// the shared expert is tensor-split (NOT whole-by-parity), the activity-ranked interleaved expert deal gives
// both cards an equal count AND an equal hot+cold mix (Leon's correction 1), the no-signal fallback is index
// parity, and every manifest tensor role has a placement (with the unknowns named).
#include "basalt/models/qwen4exp/plan/tp_rank.hpp"

#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::plan;

namespace {

int failures = 0;
void ok(bool cond, const std::string& what) {
    std::printf("%s %s\n", cond ? "ok  " : "FAIL", what.c_str());
    if (!cond) ++failures;
}

void cover(const std::vector<core::GdnRun>& runs, int64_t axis, const std::string& what) {
    std::vector<char> seen(static_cast<size_t>(axis), 0);
    bool good = true;
    for (const auto& r : runs)
        for (int64_t i = r.start; i < r.start + r.len; ++i) {
            if (i < 0 || i >= axis || seen[static_cast<size_t>(i)]) { good = false; break; }
            seen[static_cast<size_t>(i)] = 1;
        }
    int64_t total = 0;
    for (const auto& r : runs) total += r.len;
    ok(good && total == axis, what);
}

}  // namespace

int main() {
    core::ModelGeometry g;   // the shipped defaults ARE the model's contract (see the archived tp-10 test)
    ok(fn_tp_check(g, 2).empty(), "the real geometry passes the TP check");
    ok(!fn_tp_check(g, 3).empty(), "3 cards refused (2 only for now)");
    {
        core::ModelGeometry bad = g;
        bad.n_head_kv = 3;
        ok(!fn_tp_check(bad, 2).empty(), "odd kv heads refused");
        core::ModelGeometry bad2 = g;
        bad2.ssm_v_heads = 46;
        ok(!fn_tp_check(bad2, 2).empty(), "GDN value grouping not whole refused");
        core::ModelGeometry bad3 = g;
        bad3.n_expert = 255;
        ok(!fn_tp_check(bad3, 2).empty(), "an odd expert count refused (the deal needs equal counts)");
        core::ModelGeometry bad4 = g;
        bad4.n_ff = 639;
        ok(!fn_tp_check(bad4, 2).empty(), "an odd shared-expert width refused (the tensor split needs halves)");
    }

    std::string err;
    FnRankPlan p0 = fn_rank_plan(g, 2, 0, err);
    ok(err.empty(), "rank 0 plans clean");
    FnRankPlan p1 = fn_rank_plan(g, 2, 1, err);
    ok(err.empty(), "rank 1 plans clean");
    ok(p0.card.n_head == 12 && p0.card.n_head_kv == 1, "half-wide QSA mixers per card");
    ok(p0.card.ssm_k_heads == 8 && p0.card.ssm_v_heads == 24, "GDN 8 keys / 24 values per card");
    ok(p0.check().empty(), "rank 0 self-check clean");
    ok(p1.check().empty(), "rank 1 self-check clean");

    // axis partitions across the two cards, every sliced axis exactly once
    {
        std::vector<core::GdnRun> both = p0.q_rows();
        auto r1 = p1.q_rows();
        both.insert(both.end(), r1.begin(), r1.end());
        cover(both, 2 * g.n_head * g.head_dim, "attn_q rows: both cards cover the axis exactly");
        both = p0.kv_rows();
        auto kr = p1.kv_rows();
        both.insert(both.end(), kr.begin(), kr.end());
        cover(both, g.n_head_kv * g.head_dim, "attn_k/v rows cover exactly");
        both = p0.qkv_rows();
        auto qr = p1.qkv_rows();
        both.insert(both.end(), qr.begin(), qr.end());
        cover(both, 2 * g.ssm_k_heads * g.ssm_state_size + g.ssm_value_dim, "GDN qkv rows cover exactly");
        both = p0.v_rows(g.ssm_state_size);
        auto vr = p1.v_rows(g.ssm_state_size);
        both.insert(both.end(), vr.begin(), vr.end());
        cover(both, g.ssm_value_dim, "GDN gate/z/state rows cover exactly");
        // the shared expert's split (Leon's correction 2): halves of the n_ff axis, disjoint and covering
        both = p0.shexp_rows();
        auto sr = p1.shexp_rows();
        both.insert(both.end(), sr.begin(), sr.end());
        cover(both, g.n_ff, "the shared expert's gate/up rows split into disjoint covering halves");
        auto same_runs = [](const std::vector<core::GdnRun>& a, const std::vector<core::GdnRun>& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i)
                if (a[i].start != b[i].start || a[i].len != b[i].len) return false;
            return true;
        };
        ok(same_runs(p0.shexp_cols(), p0.shexp_rows()) && same_runs(p1.shexp_cols(), p1.shexp_rows()),
           "the shared expert's down columns are the same halves (the partials exchange)");
    }
    for (const auto& c : p0.q_rows()) ok(c.start % 256 == 0 && c.len % 256 == 0, "attention row runs 256-aligned");
    for (const auto& c : p0.v_rows(g.ssm_state_size))
        ok(c.start % 128 == 0 && c.len % 128 == 0, "GDN value row runs 128-aligned");

    // the loader map: every head-sliced role of every layer, plus the shared expert's row halves
    {
        auto m0 = fn_row_slices(p0), m1 = fn_row_slices(p1);
        ok(m0.size() == (size_t) (5 * g.n_layers) && m1.size() == m0.size(),
           "the slice map covers 3 mixer roles + 2 shared-expert roles x every layer");
        int64_t rows0 = 0, rows1 = 0;
        for (const auto& kv : m0)
            for (const auto& r : kv.second) rows0 += r.len;
        for (const auto& kv : m1)
            for (const auto& r : kv.second) rows1 += r.len;
        const int64_t want = 12 * (2 * g.n_head * g.head_dim + 2 * g.n_head_kv * g.head_dim) +
                             36 * (2 * g.ssm_conv_channels + g.ssm_value_dim) + 2 * g.n_layers * g.n_ff;
        ok(rows0 == want / 2 && rows1 == want - want / 2,
           "both cards' slices together cover exactly the sliced rows");
        ok(m0.count("blk.3.attn_q.weight") && m0.count("blk.0.attn_qkv.weight") &&
               m0.count("blk.0.ssm_conv1d.weight") && m0.count("blk.0.ffn_gate_shexp.weight"),
           "the map names per-kind roles and the shared-expert halves on the right layers");
        ok(!m0.count("blk.3.ssm_out.weight") && !m0.count("blk.0.hc_ffn_up.weight"),
           "replicated roles appear in no slice");
    }

    // the column-slice policy: ONLY the shared expert's down projection (Leon's correction 2)
    ok(FnRankPlan::wants_columns("ffn_down_shexp.weight"), "the shared expert's down is the one column slice");
    ok(!FnRankPlan::wants_columns("attn_output.weight") && !FnRankPlan::wants_columns("ssm_out.weight") &&
           !FnRankPlan::wants_columns("attn_qkv.weight"),
       "the replicated output projections and the row-sliced mixers want no columns");

    // ---- Leon's correction 2: the shared expert is TENSOR-SPLIT, not whole-by-parity ----
    {
        int split = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            bool unk = false;
            if (p0.placement("ffn_gate_shexp.weight", l, &unk) == FnPlace::SharedSplit &&
                p0.placement("ffn_up_shexp.weight", l, &unk) == FnPlace::SharedSplit &&
                p0.placement("ffn_down_shexp.weight", l, &unk) == FnPlace::SharedSplit)
                ++split;
        }
        ok(split == (int) g.n_layers, "every layer's shared expert is SharedSplit (no parity ownership left)");
    }

    // ---- Leon's correction 1: the activity-ranked interleaved deal ----
    {
        // synthetic activity: a hot half and a cold half per layer, hot = low indices (the deal must NOT let
        // one card take the whole hot half - that is what parity would do if heat tracked the index)
        const int64_t L = 4, E = 64;
        std::vector<std::pair<int32_t, int32_t>> ranked;
        for (int64_t l = 0; l < L; ++l)
            for (int64_t e = 0; e < E; ++e) ranked.emplace_back((int32_t) l, (int32_t) e);   // descending activity
        ExpertDeal d = ExpertDeal::from_activity(ranked, L, E, 2);
        bool equal_counts = true, mix_balanced = true;
        for (int64_t l = 0; l < L; ++l) {
            int64_t c0 = 0, c1 = 0, hot0 = 0, hot1 = 0;
            for (int64_t e = 0; e < E; ++e) {
                const int8_t o = d.owner_of(l, e);
                if (o < 0) { equal_counts = false; break; }
                (o == 0 ? c0 : c1)++;
                if (e < E / 2) (o == 0 ? hot0 : hot1)++;   // the hot half of the activity order
            }
            if (c0 != E / 2 || c1 != E / 2) equal_counts = false;
            if (hot0 != E / 4 || hot1 != E / 4) mix_balanced = false;
        }
        ok(equal_counts, "the interleaved deal gives both cards an equal expert count");
        ok(mix_balanced, "and an equal hot+cold mix (the hot half deals 1:1, not wholesale to one card)");
        // interleaving, not contiguous: expert 0 (hottest) and expert 1 land on DIFFERENT cards
        ok(d.owner_of(0, 0) != d.owner_of(0, 1), "consecutive activity ranks land on different cards (interleaved)");
        // determinism: the same input gives the same table
        ExpertDeal d2 = ExpertDeal::from_activity(ranked, L, E, 2);
        ok(d2.owner == d.owner, "the deal is deterministic");
        // a partial profile: unranked experts fall back to index parity
        std::vector<std::pair<int32_t, int32_t>> partial(ranked.begin(), ranked.begin() + E / 2);
        ExpertDeal dp = ExpertDeal::from_activity(partial, L, E, 2);
        bool fallback_ok = true;
        for (int64_t l = 0; l < L; ++l)
            for (int64_t e = E / 2; e < E; ++e)
                if (dp.owner_of(l, e) != (int8_t) (e % 2)) fallback_ok = false;
        ok(fallback_ok, "unranked experts fall back to index parity");
        // the no-signal fallback IS the archived parity policy
        ExpertDeal par = ExpertDeal::parity(L, E, 2);
        bool par_ok = true;
        for (int64_t l = 0; l < L; ++l)
            for (int64_t e = 0; e < E; ++e)
                if (par.owner_of(l, e) != (int8_t) (e % 2)) par_ok = false;
        ok(par_ok, "ExpertDeal::parity is expert-id parity (the skew-neutral no-signal policy)");
    }

    // the manifest roles all have placements, and the output projections are REPLICATED (activations exchange first)
    const std::vector<std::string> qsa = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                          "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_proj.weight",
                                          "indexer.k_proj.weight", "hc_attn_up.weight", "hc_ffn_down.weight",
                                          "ffn_gate_inp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                                          "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"};
    const std::vector<std::string> gdn = {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_alpha.weight",
                                          "ssm_beta.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_a",
                                          "ssm_norm.weight"};
    for (const auto& n : qsa) {
        bool unk = false;
        p0.placement(n, 3, &unk);
        ok(!unk, "QSA role placed: " + n);
    }
    for (const auto& n : gdn) {
        bool unk = false;
        p0.placement(n, 0, &unk);
        ok(!unk, "GDN role placed: " + n);
    }
    ok(p0.placement("attn_output.weight", 3) == FnPlace::Replicated, "attn_output replicated (activations over the mailbox)");
    ok(p0.placement("ssm_out.weight", 0) == FnPlace::Replicated, "ssm_out replicated (activations over the mailbox)");
    ok(p0.placement("hc_ffn_up.weight", 0) == FnPlace::Replicated, "the hc stacks stay replicated");
    ok(p0.placement("indexer.q_proj.weight", 3) == FnPlace::Replicated, "the QSA indexer stays replicated");
    ok(p0.placement("attn_qkv.weight", 0) == FnPlace::RankRows && p0.placement("attn_q.weight", 3) == FnPlace::RankRows,
       "input-side projections slice rows by heads");
    bool unk = false;
    p0.placement("mystery.thing.weight", 0, &unk);
    ok(unk, "unknown names are named as unknown");

    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}