// tests/models/qwen4exp/load/ep_tier_test.cpp - A2.5's pure laws, the ones the engine, the device kernels and
// this test all read from one place: the RAM tier's ownership split (kinds 4 / 5 — dm_ram_tier), the rank-relative
// ownership table (ep_owner_relative — the per-rank classification), the tier combine's row-source law
// (dm_combine_tier_source), the init guards (ep_tier_owned / ep_ingraph_covered), the pool's serve filter
// (ep_pool_serves) and the deal-ownership table's build (ep_owner_table) — the last one tied to the REAL deal:
// the exposed table must equal deal_experts_interleaved's answer at the TP2 Qwen4-35B-A3B-MXFP8 shape.  Host only.
#include "basalt/model/multi_gpu.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/decode/ep_tier.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using basalt::kernels::dm_combine_tier_source;
using basalt::kernels::dm_ram_tier;
using basalt::core::ep_ingraph_covered;
using basalt::core::ep_owner_relative;
using basalt::core::ep_owner_table;
using basalt::core::ep_pool_serves;
using basalt::core::ep_tier_owned;

int failures = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

// the deal itself (src/model/multi_gpu.cpp): the engine's one ownership law, retained unchanged
using basalt::model::deal_experts_interleaved;

// the ownership split: under the tier, an entry no residency holds is THIS rank's RAM-cold (4) or the
// peer's (5) by the RANK-RELATIVE ownership (0: this rank owns it, 1: the peer); off-tier it stays the
// CPU pool's -1.  The one law serves both ranks because dm_init uploads the rank-relative table.
void test_dm_ram_tier() {
    CHECK(dm_ram_tier(0, true) == 4);    // this rank's cold -> its pool serves it
    CHECK(dm_ram_tier(1, true) == 5);    // the peer's cold -> the peer's pool serves it
    CHECK(dm_ram_tier(0, false) == -1);
    CHECK(dm_ram_tier(1, false) == -1);
}

// the rank-relative ownership table: the per-rank classification.  An ABSOLUTE table (0 rank 0, 1 rank 1)
// read by dm_ram_tier would be correct on rank 0 only and INVERTED on rank 1 — this is the inversion the
// relative table removes.  Unplaced (-1) stays -1 on either rank.
void test_ep_owner_relative() {
    const std::vector<int8_t> abs = {0, 1, 0, 1, -1, 0};   // 0 rank 0, 1 rank 1, -1 unplaced
    // rank 0: its own (abs 0) reads 0, the peer's (abs 1) reads 1
    const std::vector<int8_t> r0 = ep_owner_relative(abs, 0);
    CHECK(r0[0] == 0 && r0[1] == 1 && r0[2] == 0 && r0[3] == 1 && r0[4] == -1 && r0[5] == 0);
    // rank 1: its own (abs 1) reads 0, the peer's (abs 0) reads 1 — INVERTED vs rank 0
    const std::vector<int8_t> r1 = ep_owner_relative(abs, 1);
    CHECK(r1[0] == 1 && r1[1] == 0 && r1[2] == 1 && r1[3] == 0 && r1[4] == -1 && r1[5] == 1);
    // the relative table feeds dm_ram_tier: self -> 4, peer -> 5, on EITHER rank
    CHECK(dm_ram_tier(r0[0], true) == 4 && dm_ram_tier(r0[1], true) == 5);   // rank 0: own -> 4, peer -> 5
    CHECK(dm_ram_tier(r1[1], true) == 4 && dm_ram_tier(r1[0], true) == 5);   // rank 1: own -> 4, peer -> 5
    // the relative table still satisfies the guard's value check (0 / 1 / -1)
    int64_t bad = 0;
    std::vector<int8_t> owned(r1.begin(), r1.end());
    owned[4] = 0;   // place the unplaced one so the guard passes
    CHECK(ep_tier_owned(owned.data(), owned.size(), bad));
}

// the tier combine's row-source law: kind 0 reads the parts (this rank's VRAM-hot), kind 4 reads the
// pool's mapped rows (this rank's RAM-cold), every other kind reads nothing (exact 0.0 — the peer rank's
// combine and the all-reduce count it)
void test_dm_combine_tier_source() {
    CHECK(dm_combine_tier_source(0) == 0);
    CHECK(dm_combine_tier_source(4) == 1);
    CHECK(dm_combine_tier_source(1) == -1);
    CHECK(dm_combine_tier_source(2) == -1);   // peer VRAM-hot: the owner's combine + all-reduce
    CHECK(dm_combine_tier_source(3) == -1);   // further peer
    CHECK(dm_combine_tier_source(5) == -1);   // peer RAM-cold: the peer's pool serves it
    CHECK(dm_combine_tier_source(-1) == -1);  // the route's duplicate-id edge: nobody
}

// the tier's init guard: the deal-ownership table must cover every (l, e) with a rank
void test_ep_tier_owned() {
    int64_t bad = 0;
    const std::vector<int8_t> none;
    CHECK(!ep_tier_owned(nullptr, 8, bad) && bad == -1);
    CHECK(!ep_tier_owned(none.data(), 0, bad) && bad == -1);
    const std::vector<int8_t> full(6, 0);
    CHECK(ep_tier_owned(full.data(), full.size(), bad) && bad == -1);
    std::vector<int8_t> mixed = {0, 1, 0, 1};
    CHECK(ep_tier_owned(mixed.data(), mixed.size(), bad));
    mixed[2] = 2;
    CHECK(!ep_tier_owned(mixed.data(), mixed.size(), bad) && bad == 2);
    mixed[2] = -1;
    CHECK(!ep_tier_owned(mixed.data(), mixed.size(), bad) && bad == 2);
}

// A2's guard, unchanged by A2.5: every (l, e) owned by one rank's VRAM (local or peer)
void test_ep_ingraph_covered() {
    int64_t bl = -7, be = -7;
    const std::vector<int32_t> h0 = {3, -1, -1, 7};
    const std::vector<int32_t> h1 = {-1, 2, -1, -1};
    // n_expert=2: (0,0) h0=3 ✓, (0,1) h1=2 ✓, (1,0) neither ✗, (1,1) h0=7 ✓
    CHECK(!ep_ingraph_covered(h0.data(), h1.data(), 4, 2, bl, be));
    CHECK(bl == 1 && be == 0);
    // full coverage: the peer table holds the local -1s
    const std::vector<int32_t> h1b = {-1, 2, 5, -1};
    CHECK(ep_ingraph_covered(h0.data(), h1b.data(), 4, 2, bl, be));
    // a peer table of nothing: the first local -1 is uncovered
    const std::vector<int32_t> hz = {-1, -1, -1, -1};
    CHECK(!ep_ingraph_covered(h0.data(), hz.data(), 4, 2, bl, be));
    CHECK(bl == 0 && be == 1);
}

// the pool's serve filter: under the tier exactly the kind-4 entries; off-tier the CPU entries (kind < 0)
void test_ep_pool_serves() {
    CHECK(ep_pool_serves(4, true));
    CHECK(!ep_pool_serves(0, true));
    CHECK(!ep_pool_serves(2, true));
    CHECK(!ep_pool_serves(5, true));
    CHECK(!ep_pool_serves(-1, true));
    CHECK(ep_pool_serves(-1, false));
    CHECK(ep_pool_serves(-2, false));
    CHECK(!ep_pool_serves(0, false));
    CHECK(!ep_pool_serves(2, false));
    CHECK(!ep_pool_serves(4, false));
    CHECK(!ep_pool_serves(5, false));
}

// the ownership table from the deal: placed pairs get their rank, unplaced stay -1 (the guard refuses)
void test_ep_owner_table() {
    // two layers of four experts; the deal places every pair, alternating by heat
    std::vector<int64_t> order = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<int> owner = {0, 1, 0, 1, 1, 0, 1, 0};
    std::vector<int8_t> table(8, -1);
    ep_owner_table(table, owner, order);
    for (int8_t v : table) CHECK(v == 0 || v == 1);
    int64_t bad = 0;
    CHECK(ep_tier_owned(table.data(), table.size(), bad));
    CHECK(table[0] == 0 && table[1] == 1 && table[6] == 1 && table[7] == 0);
    // an unplaced pair (-1) stays -1 and the guard refuses the table
    std::vector<int8_t> table2(8, -1);
    std::vector<int> owner2 = {0, 1, 0, 1, 1, 0, 1, -1};
    ep_owner_table(table2, owner2, order);
    CHECK(table2[7] == -1);
    CHECK(!ep_tier_owned(table2.data(), table2.size(), bad) && bad == 7);
}

// the table the Verifier exposes (set_ep_owner / ep_owner) IS the deal's answer: replay the engine's flow
// (cache_size.cpp: hottest-first order, per-pair bytes, unlimited seats) at the TP2 Qwen4-35B-A3B-MXFP8
// shape — 40 routed layers x 256 experts (the 12-15 tier starts dealt 5120 experts per rank of 10240) —
// and every pair's byte at [layer * n_expert + e] must hold exactly the rank deal_experts_interleaved
// put it on.  The two ranks' uploads (ep_owner_relative) must carry the same answer in each rank's
// reading: the route kernel's law (dm_ram_tier: owner 0 -> kind 4, owner 1 -> kind 5) then splits the
// cold experts by DEAL OWNERSHIP, not by VRAM residency.
void test_exposed_table_is_the_deal_q435_tp2() {
    const int64_t n_layers = 40, n_expert = 256;
    const size_t LE = (size_t) n_layers * (size_t) n_expert;   // 10240 pairs
    // a deterministic profile: every third pair listed, hottest first in e-major order (so the order is
    // not the index order — the table's (l, e) indexing and the deal's per-pair answer must survive a
    // real permutation); the pairs it does not list follow in index order (the deal's equal-heat tie-break)
    std::vector<char> listed(LE, 0);
    std::vector<int64_t> order;
    order.reserve(LE);
    for (int64_t e = 0; e < n_expert; ++e)
        for (int64_t l = 0; l < n_layers; ++l) {
            const int64_t p = l * n_expert + e;
            if (p % 3 == 0) {
                listed[(size_t) p] = 1;
                order.push_back(p);
            }
        }
    const int64_t n_listed = (int64_t) order.size();
    for (int64_t p = 0; p < (int64_t) LE; ++p)
        if (!listed[(size_t) p]) order.push_back(p);
    CHECK(order.size() == LE);
    // the bytes and heat the engine hands the deal: per-pair blob sizes (MXFP8-scale, varying by layer
    // so the deal's accounting is real), listed pairs hottest-first, the rest heat 0
    std::vector<uint64_t> bytes;
    std::vector<double> heat;
    bytes.reserve(LE);
    heat.reserve(LE);
    for (size_t i = 0; i < order.size(); ++i) {
        const int64_t l = order[i] / n_expert;
        bytes.push_back(((uint64_t) 2 + (uint64_t) (l % 5)) << 20);   // 2..6 MiB by layer
        heat.push_back(listed[(size_t) order[i]] ? (double) (n_listed - (int64_t) i) : 0.0);
    }
    // no room limit: the alternating seats hold (cache_size's {1<<62, 1<<62}), TP2
    const std::vector<uint64_t> room = {uint64_t{1} << 62, uint64_t{1} << 62};
    const std::vector<int> owner = deal_experts_interleaved(bytes, heat, room, 2);
    CHECK(owner.size() == LE);
    std::vector<int8_t> table(LE, -1);
    ep_owner_table(table, owner, order);
    // every dealt pair reads back at [layer * n_expert + e] with the deal's rank (one count, not 10240 CHECKs)
    size_t mismatches = 0;
    for (size_t i = 0; i < LE; ++i)
        if (table[(size_t) order[i]] != (int8_t) owner[i] && mismatches++ == 0)
            std::fprintf(stderr, "  first mismatch at order[%zu]=(%lld,%lld): deal %d, table %d\n", i,
                         (long long) (order[i] / n_expert), (long long) (order[i] % n_expert), owner[i],
                         (int) table[(size_t) order[i]]);
    CHECK(mismatches == 0);
    // the whole shape covered with a rank, and split 5120 / 5120 as the 12-15 tier starts logged it
    int64_t n0 = 0, n1 = 0;
    for (int8_t v : table) {
        if (v == 0) ++n0;
        else if (v == 1) ++n1;
    }
    CHECK(n0 == 5120 && n1 == 5120);
    int64_t bad = 0;
    CHECK(ep_tier_owned(table.data(), table.size(), bad));
    // the per-rank device copies: rank 0's upload reads the absolute table, rank 1's inverts it, and the
    // ONE route law (dm_ram_tier) yields 4 for own-cold and 5 for the peer's on EITHER rank
    const std::vector<int8_t> rel0 = ep_owner_relative(table, 0);
    const std::vector<int8_t> rel1 = ep_owner_relative(table, 1);
    size_t rel_bad = 0;
    for (size_t i = 0; i < LE; ++i) {
        if (rel0[i] != table[i]) ++rel_bad;
        if (rel1[i] != (int8_t) (1 - table[i])) ++rel_bad;
        if (dm_ram_tier(rel0[i], true) != (rel0[i] == 0 ? 4 : 5)) ++rel_bad;
        if (dm_ram_tier(rel1[i], true) != (rel1[i] == 0 ? 4 : 5)) ++rel_bad;
    }
    CHECK(rel_bad == 0);
    // one explicit (l, e) spot: the pair (37, 11) sits at byte 37 * n_expert + 11 and holds its deal rank
    const size_t spot = 37 * 256 + 11;
    size_t spot_pos = LE;
    for (size_t i = 0; i < LE; ++i)
        if (order[i] == (int64_t) spot) spot_pos = i;
    CHECK(spot_pos < LE && table[spot] == (int8_t) owner[spot_pos]);
    CHECK(table.size() == LE);   // n_layers * n_expert bytes for the device copy
}
}  // namespace

int main() {
    test_dm_ram_tier();
    test_ep_owner_relative();
    test_dm_combine_tier_source();
    test_ep_tier_owned();
    test_ep_ingraph_covered();
    test_ep_pool_serves();
    test_ep_owner_table();
    test_exposed_table_is_the_deal_q435_tp2();
    if (failures != 0) {
        std::fprintf(stderr, "%d CHECK(s) failed\n", failures);
        return 1;
    }
    std::printf("ep_tier_test: all checks passed\n");
    return 0;
}