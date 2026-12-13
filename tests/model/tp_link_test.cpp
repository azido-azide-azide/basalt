// tests/model/tp_link_test.cpp - CPU: the TP link's pure host logic (inbox piece splitting, the ring's slots).
// The link itself (buffers, all-reduce, timeout/reset) is exercised by tp_link_parity (GPU).
#include "basalt/model/tp_link.hpp"

#include <cstdio>

using namespace basalt::model;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

int main() {
    // piece splitting: 0 -> 0; within the inbox -> 1; one over -> 2; the chunked decode/prompt shapes -> 4
    check(tp_piece_count(0, 65536) == 0, "zero elems is no piece");
    check(tp_piece_count(16384, 65536) == 1, "a payload within the inbox is one piece");
    check(tp_piece_count(65536, 65536) == 1, "exactly the inbox is one piece");
    check(tp_piece_count(65537, 65536) == 2, "one element over the inbox is two pieces");
    check(tp_piece_count(200000, 65536) == 4, "200000 over 65536 is four pieces");
    check(tp_piece_count(100, 0) == 0, "no capacity is no piece");
    // the ring: an epoch of ep uses slot ep & (kSlots - 1), cycling 0..3 (a 4-slot ring)
    for (uint64_t ep = 0; ep < 40; ++ep) {
        const int slot = (int) (ep & (uint64_t) (TpSync::kSlots - 1));
        check(slot == (int) (ep % 4), "the ring's slots cycle");
    }
    if (failures) {
        std::printf("tp_link_test: %d failures\n", failures);
        return 1;
    }
    std::printf("tp_link_test: all checks passed\n");
    return 0;
}