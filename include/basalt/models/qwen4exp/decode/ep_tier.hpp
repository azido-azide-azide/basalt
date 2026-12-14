// basalt/models/qwen4exp/decode/ep_tier.hpp - A2.5's pure laws: the EP ingraph tier's init guards, the
// pool's serve filter and the deal-ownership table the tier reads.  One place, so the engine, the device
// code's host mirrors and the CPU tests all read the same rules (the kinds themselves are dm_ram_tier /
// dm_combine_tier_source in kernels/dec_moe.hpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

/// A2 init guard (ingraph, no RAM tier): every (layer, expert) of the residency tables is owned by one
/// of the two ranks — the local residency (h_res) or the peer's (ep_res) — so the device plan never files
/// an entry for the CPU pool (counts[3] > 0), which the in-graph combine has no path to serve.  False
/// with the first uncovered (l, e).
inline bool ep_ingraph_covered(const int32_t* h_res, const int32_t* ep_res, size_t n, int64_t n_expert,
                               int64_t& bad_l, int64_t& bad_e) {
    for (size_t i = 0; i < n; ++i) {
        if ((h_res != nullptr && h_res[i] >= 0) || (ep_res != nullptr && ep_res[i] >= 0)) continue;
        bad_l = (int64_t) (i / (size_t) n_expert);
        bad_e = (int64_t) (i % (size_t) n_expert);
        return false;
    }
    return true;
}

/// A2.5 init guard (ingraph + RAM tier): the deal-ownership table covers every (l, e) with a rank.  The
/// cold experts live in the RAM tier — the pool serves them on their owner's rank — so VRAM coverage is
/// not the invariant any more; the static deal is.  False when the table is missing or undersized
/// (bad = -1) or holds an entry no rank owns (bad = that entry's index); the owner values are 0 / 1.
inline bool ep_tier_owned(const int8_t* owner, size_t n, int64_t& bad) {
    if (owner == nullptr || n == 0) {
        bad = -1;
        return false;
    }
    for (size_t i = 0; i < n; ++i)
        if (owner[i] != 0 && owner[i] != 1) {
            bad = (int64_t) i;
            return false;
        }
    bad = -1;
    return true;
}

/// A2.5 pool filter: does this rank's pool serve entry `kind`?  Under the EP ingraph tier exactly the
/// kind-4 (own-RAM-cold) entries — the peer's kind-5 entries are the peer rank's pool's job, and the
/// route's kind -1 edge (a duplicated id within a token) is served by nobody there (the combine counts
/// it as an exact 0.0).  Off-tier, the pool serves the CPU entries (kind < 0) as always.
inline bool ep_pool_serves(int32_t kind, bool tier) { return tier ? kind == 4 : kind < 0; }

/// A2.5: the (l, e)-indexed deal-ownership table from the deal's per-pair answer.  `owner[i]` is the
/// rank the deal placed pair `order[i]` (l * n_expert + e) on (0 / 1; -1: unplaced — the entry stays
/// -1 and ep_tier_owned refuses it).  `out` is pre-sized to n_layers * n_expert.
inline void ep_owner_table(std::vector<int8_t>& out, const std::vector<int>& owner,
                           const std::vector<int64_t>& order) {
    for (size_t i = 0; i < owner.size() && i < order.size(); ++i) {
        const int64_t p = order[i];
        if (p < 0 || p >= (int64_t) out.size()) continue;
        out[(size_t) p] = (int8_t) (owner[i] == 0 || owner[i] == 1 ? owner[i] : -1);
    }
}

/// A2.5 (per-rank classification): the ownership table as THIS rank sees it — 0 where this rank owns the
/// entry (its own pool serves it, kind 4), 1 where the peer owns it (the peer's pool serves it, kind 5),
/// -1 unplaced.  The route kernel reads the RANK-RELATIVE copy (dm_init uploads ep_owner_relative); the
/// one law (owner == 0 -> 4, else 5) then serves both ranks — an absolute table would be correct on rank 0
/// only and INVERTED on rank 1.  The guard (ep_tier_owned) and the boot log read the absolute table.
inline std::vector<int8_t> ep_owner_relative(const std::vector<int8_t>& owner, int rank) {
    std::vector<int8_t> rel(owner.size());
    for (size_t i = 0; i < owner.size(); ++i) {
        const int8_t own = owner[i];
        rel[i] = own == (int8_t) rank ? 0 : (own == (int8_t) (1 - rank) ? 1 : -1);
    }
    return rel;
}

}  // namespace basalt::core