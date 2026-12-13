#pragma once
// include/basalt/models/qwen4exp/plan/tp_rank.hpp - the tensor-parallel card plan for the qwen4exp MoE model,
// re-derived for the fragment loader (MOE-4, Leon's design pick 2026-12-13: Design A - mixer TP + whole-expert
// expert-parallel - with two corrections that supersede the archived tp-10 policy):
//
//   1. ROUTED EXPERTS are placed by an ACTIVITY-RANKED INTERLEAVED DEAL (ExpertDeal), not by expert-id parity:
//      each layer's experts are ranked by the engine's usage signal (the expert profile's descending-frequency
//      ranking - the saved usage counters; no calibration run) and dealt alternately, so both cards hold an
//      equal count AND an equal hot+cold mix.  With no usage signal the deal falls back to index parity, which
//      MOE-1 measured skew-neutral (routing heat is perpendicular to expert index; parity imbalance 0.06%).
//   2. The SHARED EXPERT is a NON-EXPERT part: tensor-split per the dense port's FFN rules (gate/up row-split
//      on the n_ff axis, down column-split with the partial sums exchanged over the mailbox), NOT whole-and-
//      alternately-owned by layer parity.
//
// The rest follows the proven Design-A cut: the mixer OUTPUT projections (QSA attn_output, GDN ssm_out) are
// REPLICATED - both cards hold the whole weight, the cards' head activations cross the mailbox BEFORE the
// projection, and both cards then compute the identical block output from identical inputs (one rounding,
// bit-equal on both cards).  The hc streams, the router and the norms are replicated.  The card's GDN slice is
// its key-head range (core::GdnHeadSlice).  Head, embedding, PLE and the MTP drafter belong to rank 0 alone.
// Every weight slice this plan asks the loader to build is a ROW range at a head boundary (whole quant blocks
// in every arena form), except the shared expert's down projection, whose column range is whole quant blocks
// too (checked at load against the blob's own type).
#include "basalt/core/gdn_head_split.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"   // core::ModelGeometry, core::is_qsa_layer

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::plan {

/// Where a tensor (or expert stream) sits in a TP group.
enum class FnPlace : uint8_t {
    Replicated,    ///< both cards hold it whole and run it on their identical inputs
    RankRows,      ///< row-parallel: this card's head runs of the output axis (a row-range slice)
    SharedSplit,   ///< the layer's shared expert, tensor-split: gate/up row halves, down column halves + exchange
    Rank0Only,     ///< head, embedding, PLE, MTP: rank 0
};

/// The routed experts' placement: an ACTIVITY-RANKED INTERLEAVED DEAL (Leon's correction 1).  Per layer, the
/// experts in descending activity are dealt alternately - hottest to rank 0, next to rank 1, and so on - so
/// both cards hold an equal count and an equal hot+cold mix.  Deterministic: activity ties break on the expert
/// index.  Built once at load from the engine's usage signal (the expert profile's ranked pairs); the deal is
/// then fixed for the process's life (the weights sit where it says).
struct ExpertDeal {
    int tp = 2;
    std::vector<std::vector<int8_t>> owner;   ///< [layer][expert] -> rank, or -1 when unplaced

    /// The deal from per-layer activity rankings: `ranked` holds each layer's (layer, expert) pairs in
    /// DESCENDING activity (the expert profile's order); pairs of one layer keep that order.  Experts a layer
    /// does not rank fall back to index parity.  `tp` must divide every layer's expert count.
    static ExpertDeal from_activity(const std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t n_layers,
                                    int64_t n_expert, int tp);

    /// The no-signal fallback: expert-id parity (the archived tp-10 policy; MOE-1 measured it skew-neutral).
    static ExpertDeal parity(int64_t n_layers, int64_t n_expert, int tp);

    int owner_of(int64_t layer, int64_t expert) const {
        if (layer < 0 || layer >= (int64_t) owner.size()) return -1;
        if (expert < 0 || expert >= (int64_t) owner[(size_t) layer].size()) return -1;
        return owner[(size_t) layer][(size_t) expert];
    }
    bool owns(int64_t layer, int64_t expert) const { return owner_of(layer, expert) == 0; }
};

/// One card's plan.  `card` is the geometry the card's kernels see: half the query/key/value heads and the
/// card's GDN key-head range; everything else is the full model's.
struct FnRankPlan {
    int tp = 2, rank = 0;
    core::ModelGeometry full;
    core::ModelGeometry card;
    core::GdnHeadSlice gdn;   ///< the card's GDN key-head range of the full layer

    std::string check() const;   // empty when the plan is consistent

    // ---- run providers over the ROW axis (core::GdnRun; the axes this plan slices) ----
    std::vector<core::GdnRun> qkv_rows() const;   ///< GDN fused qkv rows and the conv's channels
    std::vector<core::GdnRun> v_rows(int64_t per) const;   ///< per-value-head runs: gates (attn_gate), dt, ssm_a, alpha, beta
    std::vector<core::GdnRun> q_rows() const;     ///< QSA attn_q rows ([query | gate] pairs, in head order)
    std::vector<core::GdnRun> kv_rows() const;    ///< QSA attn_k / attn_v rows (head order)

    // ---- the shared expert's tensor split (Leon's correction 2; the dense port's FFN rules) ----
    std::vector<core::GdnRun> shexp_rows() const;   ///< gate/up rows: this card's n_ff/tp slice of the axis
    std::vector<core::GdnRun> shexp_cols() const;   ///< down columns: the same slice of the n_ff axis (partials exchange)

    ///< The rule for a manifest tensor of this layer, by bare name ("attn_q.weight", "hc_ffn_up.weight", ...).
    FnPlace placement(const std::string& name, int64_t layer, bool* unknown = nullptr) const;

    ///< True when a tensor name slices a COLUMN axis: only the shared expert's down projection (Leon's
    ///< correction 2).  Everything else this plan slices is a row range; a column request elsewhere is a
    ///< caller bug.
    static bool wants_columns(const std::string& name);

    int64_t aq() const { return (int64_t) card.n_head * card.head_dim; }    ///< the card's query width
    int64_t kv() const { return (int64_t) card.n_head_kv * card.head_dim; } ///< the card's k (and v) width
};

/// Why the geometry cannot run tensor-parallel on `tp` cards; empty when it can.
std::string fn_tp_check(const core::ModelGeometry& g, int tp);

/// The loader's per-name row slices this card needs: the head-sliced mixer weights of every layer plus the
/// shared expert's gate/up row halves, keyed `blk.<l>.<role>` (the RankRows and SharedSplit-row roles).
std::map<std::string, std::vector<core::GdnRun>> fn_row_slices(const FnRankPlan& p);

/// The plan for card `rank`; `err` (non-empty) when the check fails or the rank is out of range.
FnRankPlan fn_rank_plan(const core::ModelGeometry& g, int tp, int rank, std::string& err);

}  // namespace basalt::plan