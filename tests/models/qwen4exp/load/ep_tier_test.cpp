// tests/models/qwen4exp/load/ep_tier_test.cpp - A2.5's pure laws, the ones the engine, the device kernels and
// this test all read from one place: the RAM tier's ownership split (kinds 4 / 5 — dm_ram_tier), the tier
// combine's row-source law (dm_combine_tier_source), the init guards (ep_tier_owned / ep_ingraph_covered),
// the pool's serve filter (ep_pool_serves) and the deal-ownership table's build (ep_owner_table).  Host only.
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/decode/ep_tier.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using basalt::kernels::dm_combine_tier_source;
using basalt::kernels::dm_ram_tier;
using basalt::core::ep_ingraph_covered;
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

// the ownership split: under the tier, an entry no residency holds is this rank's RAM-cold (4) or the
// peer's (5) by the static deal; off-tier it stays the CPU pool's -1
void test_dm_ram_tier() {
    CHECK(dm_ram_tier(0, true) == 4);
    CHECK(dm_ram_tier(1, true) == 5);
    CHECK(dm_ram_tier(0, false) == -1);
    CHECK(dm_ram_tier(1, false) == -1);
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
}  // namespace

int main() {
    test_dm_ram_tier();
    test_dm_combine_tier_source();
    test_ep_tier_owned();
    test_ep_ingraph_covered();
    test_ep_pool_serves();
    test_ep_owner_table();
    if (failures != 0) {
        std::fprintf(stderr, "%d CHECK(s) failed\n", failures);
        return 1;
    }
    std::printf("ep_tier_test: all checks passed\n");
    return 0;
}