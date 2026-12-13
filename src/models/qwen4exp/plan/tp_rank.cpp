// src/models/qwen4exp/plan/tp_rank.cpp - see the header for what the cut is; this is the arithmetic.
// Re-derived for MOE-4 (Leon's design pick 2026-12-13): the archived tp-10 cut with the two corrections -
// the activity-ranked interleaved expert deal and the shared expert's tensor split.
#include "basalt/models/qwen4exp/plan/tp_rank.hpp"

#include <algorithm>

namespace basalt::plan {

std::string fn_tp_check(const core::ModelGeometry& g, int tp) {
    if (tp != 2) return "qwen4exp: tensor parallelism supports 2 cards for now";
    if (g.n_head % tp) return "qwen4exp: query heads must divide the cards";
    if (g.n_head_kv % tp) return "qwen4exp: attention key-value heads must divide the cards";
    if ((g.n_head / tp) % (g.n_head_kv / tp)) return "qwen4exp: the per-card head grouping would not be whole";
    if (g.ssm_k_heads % tp) return "qwen4exp: GDN key heads must divide the cards";
    if (g.ssm_v_heads % tp) return "qwen4exp: GDN value heads must divide the cards";
    if ((g.ssm_v_heads / tp) % (g.ssm_k_heads / tp)) return "qwen4exp: the per-card GDN value grouping would not be whole";
    // row slices land at head boundaries: multiples of head_dim (256) and state (128) times head counts.
    if ((g.n_head / tp) * g.head_dim % 256) return "qwen4exp: the per-card attention rows are not whole 256-value blocks";
    if ((g.ssm_v_heads / tp) * g.ssm_state_size % 128) return "qwen4exp: the per-card GDN rows are not whole 128-value blocks";
    if (g.qsa_interval <= 0 || g.n_layers % g.qsa_interval) return "qwen4exp: the layer mix does not split into whole QSA intervals";
    if (g.n_expert > 0 && g.n_expert % tp) return "qwen4exp: the expert count does not divide the cards";
    if (g.n_ff % tp) return "qwen4exp: the shared expert's width does not divide the cards";
    return {};
}

FnRankPlan fn_rank_plan(const core::ModelGeometry& g, int tp, int rank, std::string& err) {
    FnRankPlan p;
    if (err = fn_tp_check(g, tp); !err.empty()) return p;
    if (rank < 0 || rank >= tp) {
        err = "qwen4exp: card rank " + std::to_string(rank) + " is not in a " + std::to_string(tp) + "-card group";
        return p;
    }
    p.tp = tp;
    p.rank = rank;
    p.full = g;
    p.card = g;
    p.card.n_head = g.n_head / tp;
    p.card.n_head_kv = g.n_head_kv / tp;
    p.card.ssm_k_heads = g.ssm_k_heads / tp;
    p.card.ssm_v_heads = g.ssm_v_heads / tp;
    p.card.ssm_conv_channels = g.ssm_conv_channels / tp;   ///< (2·nk + nv)·s with the card's heads
    p.card.ssm_value_dim = g.ssm_value_dim / tp;
    p.card.n_ff = g.n_ff / tp;   ///< the shared expert's tensor split (Leon's correction 2): the card's half
    p.gdn = core::GdnHeadSlice{static_cast<int>(g.ssm_k_heads), static_cast<int>(g.ssm_v_heads),
                               static_cast<int>(g.ssm_state_size), static_cast<int>(rank * g.ssm_k_heads / tp),
                               static_cast<int>(g.ssm_k_heads / tp)};
    if (err = p.check(); !err.empty()) return {};
    return p;
}

std::string FnRankPlan::check() const {
    if (gdn.c() != card.ssm_conv_channels) return "fn plan: the card's GDN channel count disagrees";
    if (gdn.zv() != card.ssm_value_dim) return "fn plan: the card's GDN value width disagrees";
    if (static_cast<int64_t>(gdn.nv()) != card.ssm_v_heads) return "fn plan: the card's GDN value heads disagree";
    if (aq() % 256 || kv() % 256) return "fn plan: the attention head runs are not whole 256-value blocks";
    return {};
}

std::vector<core::GdnRun> FnRankPlan::qkv_rows() const { return core::gdn_qkv_runs(gdn); }
std::vector<core::GdnRun> FnRankPlan::v_rows(int64_t per) const { return core::gdn_vhead_runs(gdn, per); }
std::vector<core::GdnRun> FnRankPlan::q_rows() const {
    return {{static_cast<int64_t>(rank) * aq() * 2, aq() * 2}};   // [query | gate] pairs, head order
}
std::vector<core::GdnRun> FnRankPlan::kv_rows() const { return {{static_cast<int64_t>(rank) * kv(), kv()}}; }

// the shared expert's tensor split (Leon's correction 2): the dense port's FFN rules - the intermediate units
// split contiguously, gate/up on the row axis, down on the column (K) axis with the partial sums exchanged.
std::vector<core::GdnRun> FnRankPlan::shexp_rows() const {
    return {{static_cast<int64_t>(rank) * (full.n_ff / tp), full.n_ff / tp}};
}
std::vector<core::GdnRun> FnRankPlan::shexp_cols() const { return shexp_rows(); }

FnPlace FnRankPlan::placement(const std::string& name, int64_t layer, bool* unknown) const {
    const bool qsa = is_qsa_layer(full, layer);
    if (unknown) *unknown = false;
    if (name == "attn_output.weight" || name == "ssm_out.weight") return FnPlace::Replicated;   // activations exchange first
    if (name == "attn_q.weight" || name == "attn_k.weight" || name == "attn_v.weight")
        return qsa ? FnPlace::RankRows : FnPlace::Replicated;
    if (name == "attn_q_norm.weight" || name == "attn_k_norm.weight") return FnPlace::Replicated;
    if (name == "attn_qkv.weight" || name == "attn_gate.weight" || name == "ssm_conv1d.weight")
        return FnPlace::RankRows;
    if (name == "ssm_alpha.weight" || name == "ssm_beta.weight" || name == "ssm_dt.bias" || name == "ssm_a" ||
        name == "ssm_norm.weight")
        return FnPlace::Replicated;   // 1-D vectors of state width: kernels take the head range
    if (name.rfind("hc_", 0) == 0 || name.rfind("indexer.", 0) == 0) return FnPlace::Replicated;
    if (name == "ffn_gate_inp.weight" || name == "ffn_gate_inp_shexp.weight") return FnPlace::Replicated;   // the router
    if (name == "ffn_gate_shexp.weight" || name == "ffn_up_shexp.weight" || name == "ffn_down_shexp.weight")
        return FnPlace::SharedSplit;   // Leon's correction 2: tensor-split, not whole-by-parity
    if (unknown) *unknown = true;
    return FnPlace::Replicated;
}

std::map<std::string, std::vector<core::GdnRun>> fn_row_slices(const FnRankPlan& p) {
    std::map<std::string, std::vector<core::GdnRun>> m;
    const auto qkv = p.qkv_rows();
    const auto gate = p.v_rows(p.full.ssm_state_size);
    const auto q = p.q_rows();
    const auto kv = p.kv_rows();
    const auto sh = p.shexp_rows();
    auto add = [&m](const std::string& name, const std::vector<core::GdnRun>& runs) {
        m[name] = runs;
    };
    for (int64_t l = 0; l < p.full.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (is_qsa_layer(p.full, l)) {
            add(b + "attn_q.weight", q);
            add(b + "attn_k.weight", kv);
            add(b + "attn_v.weight", kv);
        } else {
            add(b + "attn_qkv.weight", qkv);
            add(b + "attn_gate.weight", gate);
            add(b + "ssm_conv1d.weight", qkv);
        }
        add(b + "ffn_gate_shexp.weight", sh);
        add(b + "ffn_up_shexp.weight", sh);
    }
    return m;
}

bool FnRankPlan::wants_columns(const std::string& name) {
    // policy: the ONLY column slice is the shared expert's down projection (Leon's correction 2, the dense
    // port's FFN down rule); anything else named like a column cut is a caller bug.
    return name == "ffn_down_shexp.weight";
}

// ---- the activity-ranked interleaved deal (Leon's correction 1) ----------------------------------------------

ExpertDeal ExpertDeal::from_activity(const std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t n_layers,
                                     int64_t n_expert, int tp) {
    ExpertDeal d;
    d.tp = tp;
    d.owner.assign((size_t) n_layers, std::vector<int8_t>((size_t) n_expert, -1));
    // per-layer activity order: the ranked pairs arrive in descending activity; a layer's pairs keep it.
    std::vector<std::vector<int32_t>> order((size_t) n_layers);
    for (const auto& [layer, e] : ranked) {
        if (layer < 0 || layer >= n_layers || e < 0 || e >= n_expert) continue;   // the caller validates elsewhere
        order[(size_t) layer].push_back(e);
    }
    for (int64_t l = 0; l < n_layers; ++l) {
        auto& row = d.owner[(size_t) l];
        // de-duplicate defensively (a malformed profile must not double-deal an expert), keeping first-seen order
        std::vector<int32_t> seen;
        seen.reserve(order[(size_t) l].size());
        for (int32_t e : order[(size_t) l])
            if (row[(size_t) e] == -1) {
                row[(size_t) e] = 0;   // mark dealt; value overwritten below
                seen.push_back(e);
            }
        int64_t deal = 0;
        for (int32_t e : seen) row[(size_t) e] = static_cast<int8_t>(deal++ % tp);   // alternate: hot, cold, hot, ...
        // unranked experts fall back to index parity (the skew-neutral no-signal policy)
        for (int64_t e = 0; e < n_expert; ++e)
            if (row[(size_t) e] == -1) row[(size_t) e] = static_cast<int8_t>(e % tp);
    }
    return d;
}

ExpertDeal ExpertDeal::parity(int64_t n_layers, int64_t n_expert, int tp) {
    ExpertDeal d;
    d.tp = tp;
    d.owner.assign((size_t) n_layers, std::vector<int8_t>((size_t) n_expert, 0));
    for (int64_t l = 0; l < n_layers; ++l)
        for (int64_t e = 0; e < n_expert; ++e) d.owner[(size_t) l][(size_t) e] = static_cast<int8_t>(e % tp);
    return d;
}

}  // namespace basalt::plan