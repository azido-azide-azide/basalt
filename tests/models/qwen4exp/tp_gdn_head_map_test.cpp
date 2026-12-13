// tests/models/qwen4exp/tp_gdn_head_map_test.cpp - the GDN head-map index law, host only: the packed local head
// map (gdn_local_head) and the grouped placement's stride form (gdn_place_groups + gdn_grouped_src_col) are the
// SAME function seen from two sides - the pair's historical wrong-output defect was exactly these two views
// disagreeing (a contiguous `rank * nv` offset instead of the key-head-group cut).  This test runs the device's
// law (gdn_grouped_src_col) against the host's (gdn_local_head) for both cards' real geometry, and pins that
// with h_v == h_k the grouped placement and the contiguous block are the same function.
#include "basalt/core/gdn_head_split.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt;

namespace {
int failures = 0;
void ok(bool cond, const std::string& what) {
    std::printf("%s %s\n", cond ? "ok  " : "FAIL", what.c_str());
    if (!cond) ++failures;
}
}  // namespace

int main() {
    // the real GDN geometry: 16 model key heads, 48 value heads, state 128 (ModelGeometry defaults)
    const core::GdnHeadSlice cards[2] = {
        core::GdnHeadSlice{16, 48, 128, 0, 8},   // rank 0: key heads [0, 8)
        core::GdnHeadSlice{16, 48, 128, 8, 8},   // rank 1: key heads [8, 16)
    };
    {
        std::vector<char> named(48, 0);
        bool once = true;
        for (const core::GdnHeadSlice& c : cards)
            for (int64_t p = 0; p < c.nv(); ++p) {
                const int64_t h = core::gdn_local_head(c, p);
                if (h < 0 || h >= 48 || named[(size_t) h]++) once = false;
            }
        ok(once, "the two cards' packed local heads name every model value head exactly once");
    }
    {
        bool agrees = true;
        for (const core::GdnHeadSlice& c : cards) {
            int64_t at = 0;
            for (const core::GdnRun& r : core::gdn_vhead_runs(c, 1))
                for (int64_t i = 0; i < r.len; ++i, ++at)
                    if (core::gdn_local_head(c, at) != r.start + i) agrees = false;
        }
        ok(agrees, "gdn_local_head reproduces gdn_vhead_runs' packed order, element for element");
    }
    {
        int moved = 0;
        for (int r = 0; r < 2; ++r)
            for (int64_t p = 0; p < cards[r].nv(); ++p)
                if (core::gdn_local_head(cards[r], p) != (int64_t) r * cards[r].nv() + p) ++moved;
        ok(moved == 32, "a key-head-group cut moves 32 of the 48 heads off the contiguous block (the damage "
                        "a rank * nv offset did)");
    }
    {
        bool placed = true;
        std::vector<char> owned(48 * 128, 0);
        for (int r = 0; r < 2; ++r) {
            const core::GdnHeadSlice& c = cards[r];
            int64_t sg = 0, dg = 0, base = 0;
            core::gdn_place_groups(c, sg, dg, base);
            ok(sg == (int64_t) c.nk * c.s && dg == (int64_t) c.h_k * c.s && base == (int64_t) c.k0 * c.s,
               "the group strides are nk * s, h_k * s and k0 * s");
            for (int64_t p = 0; p < c.nv() && placed; ++p)
                for (int64_t e = 0; e < c.s; ++e)
                    if (core::gdn_grouped_src_col(core::gdn_local_col(c, p) + e, sg, dg, base) != p * c.s + e)
                        placed = false;
            for (int64_t col = 0; col < (int64_t) c.h_v * c.s; ++col) {
                const int64_t src = core::gdn_grouped_src_col(col, sg, dg, base);
                if (src < 0) continue;
                if (src >= (int64_t) c.nv() * c.s || owned[(size_t) col]++) placed = false;
            }
        }
        ok(placed, "every card head lands on its OWN columns of the full row, and no column lands twice");
        bool covers = owned.size() == (size_t) (48 * 128);
        for (char o : owned)
            if (o != 1) covers = false;
        ok(covers, "the pair's grouped placements partition the replicated projection's column axis exactly once");
    }
    {   // with one value head per key head the cut IS contiguous: the two forms must agree, so this cannot
        // change a model whose GDN has no key-head grouping
        const core::GdnHeadSlice one{8, 8, 128, 4, 4};
        int64_t sg = 0, dg = 0, base = 0;
        core::gdn_place_groups(one, sg, dg, base);
        bool same = true;
        for (int64_t col = 0; col < (int64_t) one.h_v * one.s; ++col) {
            const int64_t grouped = core::gdn_grouped_src_col(col, sg, dg, base);
            const int64_t plain = (col >= base && col < base + (int64_t) one.nv() * one.s) ? col - base : -1;
            if (grouped != plain) same = false;
        }
        ok(same, "with h_v == h_k the grouped placement and rank * half are the same function");
    }
    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}