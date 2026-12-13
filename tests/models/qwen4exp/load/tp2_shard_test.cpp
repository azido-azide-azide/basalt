// tests/models/qwen4exp/load/tp2_shard_test.cpp - the TP=2 geometry and the dense_i8 sharding table, on the host
// only (no GPU, no pack file): what each tensor's per-card shape and bytes are, how the column tensors split,
// what the pair placement refuses before it touches a file, and WeightTable::set_shape's bookkeeping.
#include "models/qwen4exp/load/dense_i8.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace basalt::core {

// builds a table row by row (the shape-check test's fixture, same friend hook)
struct WeightTableFixture {
    static void put(WeightTable& t, const std::string& name, int64_t ne0, int64_t ne1) {
        WeightRef r;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = ne0 * ne1;
        r.kind = WeightKind::Verbatim;
        r.bytes = (uint64_t) r.elements * 4u;
        t.table_[name] = r;
    }
};

}  // namespace basalt::core

using namespace basalt;
using namespace basalt::models::qwen4exp;
using DenseI8 = basalt::models::qwen4exp::DenseI8;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}
static void check_eq(uint64_t got, uint64_t want, const char* what) {
    check(got == want, what);
    if (got != want) std::printf("     got %llu, want %llu\n", (unsigned long long) got, (unsigned long long) want);
}

static uint64_t al(uint64_t v) { return (v + 255) / 256 * 256; }

// the real model's geometry (Qwen4-35B-A3B) and a sharded tensor set with hand-computable shapes
static const char* kMeta = R"({"section": "dense_i8", "tensors": {
    "blk.0.attn_qkv.weight":       {"offset": 0,        "scales_offset": 13107200, "in": 2560, "out": 10240},
    "blk.0.attn_gate.weight":      {"offset": 13119488, "scales_offset": 20983808, "in": 2560, "out": 6144},
    "blk.0.ssm_out.weight":        {"offset": 20996096, "scales_offset": 28860416, "in": 6144, "out": 2560},
    "blk.3.attn_q.weight":         {"offset": 28870656, "scales_offset": 44599296, "in": 2560, "out": 12288},
    "blk.3.attn_output.weight":    {"offset": 44623872, "scales_offset": 52488192, "in": 6144, "out": 2560},
    "blk.0.ffn_gate_shexp.weight": {"offset": 52498432, "scales_offset": 53153792, "in": 2560, "out": 512},
    "blk.0.ffn_down_shexp.weight": {"offset": 53164032, "scales_offset": 53819392, "in": 512,  "out": 2560},
    "blk.0.ffn_gate_inp.weight":   {"offset": 53829632, "scales_offset": 55140352, "in": 2560, "out": 512},
    "output_hc_down.weight":       {"offset": 55142400, "scales_offset": 55797760, "in": 256,  "out": 256}}})";

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string err;

    // ---- tp2_geometry: the heads halve, the derived GDN widths follow, the shared expert halves into
    // shared_ff - and the routed n_ff, n_embd and everything else stay whole
    core::ModelGeometry full;   // the model's own defaults: 16 K / 48 V heads, 24 Q / 2 KV, n_ff 640
    full.n_ff = 512;            // this model's routed/shared width
    full.n_layers = 48;
    const core::ModelGeometry g = tp2_geometry(full);
    check(g.ssm_k_heads == 8 && g.ssm_v_heads == 24, "the GDN heads halve");
    check_eq((uint64_t) g.ssm_conv_channels, 2 * 8 * 128 + 24 * 128, "conv channels follow the halved heads");
    check_eq((uint64_t) g.ssm_value_dim, 24 * 128, "the value dim follows the halved v heads");
    check(g.n_head == 12 && g.n_head_kv == 1, "the QSA heads halve");
    check_eq((uint64_t) g.shared_ff, 256, "the shared expert's width halves into shared_ff");
    check(g.ffn_width() == 256 && g.n_ff == 512 && full.ffn_width() == 512, "ffn_width is the shared width once set");
    check(g.n_embd == full.n_embd && g.n_expert == full.n_expert && g.n_layers == full.n_layers &&
              g.qsa_interval == full.qsa_interval && g.ssm_state_size == full.ssm_state_size,
          "the routed width, embedding, layers and head size stay whole");
    // the sharded geometry's GDN slice is exactly one card's worth of the head split
    const core::GdnHeadSlice sharded{(int) g.ssm_k_heads, (int) g.ssm_v_heads, (int) g.ssm_state_size, 0,
                                     (int) g.ssm_k_heads};
    check(sharded.c() == g.ssm_conv_channels && sharded.zv() == g.ssm_value_dim,
          "the sharded geometry is one card's GDN head slice");

    // ---- the shard table, by tensor suffix
    using SK = DenseI8::ShardKind;
    check(DenseI8::shard_kind_of("blk.7.attn_qkv.weight") == SK::RowGdnQkv &&
              DenseI8::shard_kind_of("blk.7.attn_gate.weight") == SK::RowGdnGate &&
              DenseI8::shard_kind_of("blk.7.ssm_out.weight") == SK::ColGdnOut,
          "the GDN projections gather their head runs");
    check(DenseI8::shard_kind_of("blk.3.attn_q.weight") == SK::RowHalf &&
              DenseI8::shard_kind_of("blk.3.attn_k.weight") == SK::RowHalf &&
              DenseI8::shard_kind_of("blk.3.attn_v.weight") == SK::RowHalf &&
              DenseI8::shard_kind_of("blk.0.ffn_gate_shexp.weight") == SK::RowHalf &&
              DenseI8::shard_kind_of("blk.0.ffn_up_shexp.weight") == SK::RowHalf,
          "the QSA q/k/v and the shared expert's gate/up take row halves");
    check(DenseI8::shard_kind_of("blk.3.attn_output.weight") == SK::ColHalf &&
              DenseI8::shard_kind_of("blk.0.ffn_down_shexp.weight") == SK::ColHalf,
          "the QSA o and the shared expert's down take column halves");
    check(DenseI8::shard_kind_of("blk.0.ffn_gate_inp.weight") == SK::Replicate &&
              DenseI8::shard_kind_of("blk.0.hc_attn_norm.weight") == SK::Replicate &&
              DenseI8::shard_kind_of("output_hc_down.weight") == SK::Replicate &&
              DenseI8::shard_kind_of("mtp.fc_hidden.weight") == SK::Replicate,
          "the router, the gates and anything outside a layer replicate");

    // ---- sharded_dims + bytes_tp2 over the tensor set above, against hand-computed per-tensor sizes
    const std::set<std::string> index = {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight",
                                         "blk.3.attn_q.weight",   "blk.3.attn_output.weight",
                                         "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_down_shexp.weight",
                                         "blk.0.ffn_gate_inp.weight",     "output_hc_down.weight"};
    core::Json meta;
    DenseI8 d;
    check(core::parse_json(kMeta, std::strlen(kMeta), meta, err) && d.open(&meta, index, err), "the record opens");
    uint64_t want = 0;
    auto add = [&](const char* name, uint64_t in, uint64_t out, SK kind) {
        DenseI8::Tensor t;
        t.name = name;
        t.in = in;
        t.out = out;
        uint64_t is = 0, os = 0;
        DenseI8::sharded_dims(t, kind, is, os);
        want += al(is * os) + al(os * 4);
        return std::make_pair(is, os);
    };
    auto p = add("blk.0.attn_qkv.weight", 2560, 10240, SK::RowGdnQkv);
    check(p.first == 2560 && p.second == 5120, "a GDN row tensor keeps its width, halves its rows");
    p = add("blk.0.attn_gate.weight", 2560, 6144, SK::RowGdnGate);
    check(p.first == 2560 && p.second == 3072, "the gate halves its rows");
    p = add("blk.0.ssm_out.weight", 6144, 2560, SK::ColGdnOut);
    check(p.first == 3072 && p.second == 2560, "the out projection halves its columns");
    p = add("blk.3.attn_q.weight", 2560, 12288, SK::RowHalf);
    check(p.first == 2560 && p.second == 6144, "a row half halves its rows");
    add("blk.3.attn_output.weight", 6144, 2560, SK::ColHalf);
    add("blk.0.ffn_gate_shexp.weight", 2560, 512, SK::RowHalf);
    add("blk.0.ffn_down_shexp.weight", 512, 2560, SK::ColHalf);
    p = add("blk.0.ffn_gate_inp.weight", 2560, 512, SK::Replicate);
    check(p.first == 2560 && p.second == 512, "a replicate keeps its shape");
    add("output_hc_down.weight", 256, 256, SK::Replicate);
    check_eq(d.bytes_tp2(full), want, "bytes_tp2 is the sum of the sharded planes, aligned");
    check_eq(d.bytes_tp2(g), want, "bytes_tp2 does not depend on which geometry it is handed");
    // every plane's codes and scales sit on a 256-byte boundary, and the block is the same size on both cards
    check(want % 256 == 0, "the block's planes stay 256-byte aligned");

    // ---- the column split: plain halves, and the out projection's value-head column runs
    {
        const uint64_t in = 8, out = 4;
        std::vector<uint8_t> full_b(in * out), c0(in * out / 2, 0xEE), c1(in * out / 2, 0xEE);
        for (uint64_t r = 0; r < out; ++r)
            for (uint64_t c = 0; c < in; ++c) full_b[r * in + c] = (uint8_t) (r * 16 + c);
        tp2_split_cols(full_b.data(), in, out, SK::ColHalf, {}, {}, c0.data(), c1.data());
        bool ok = true;
        for (uint64_t r = 0; r < out; ++r)
            for (uint64_t c = 0; c < in / 2; ++c)
                ok = ok && c0[r * (in / 2) + c] == full_b[r * in + c] &&
                       c1[r * (in / 2) + c] == full_b[r * in + in / 2 + c];
        check(ok, "a ColHalf tensor splits into each row's two halves");
    }
    {
        // the real GDN geometry: 16 K / 48 V heads of 128; rank 0 the key heads 0..7, rank 1 the next 8
        const uint64_t S = 128, in = 48 * S, out = 4;
        const core::GdnHeadSlice sl0{16, 48, 128, 0, 8}, sl1{16, 48, 128, 8, 8};
        const std::vector<core::GdnRun> r0 = core::gdn_vhead_runs(sl0, S), r1 = core::gdn_vhead_runs(sl1, S);
        check(core::gdn_runs_len(r0) == in / 2 && core::gdn_runs_len(r1) == in / 2,
              "the two head slices cover the columns without overlap");
        std::vector<uint8_t> full_b(in * out), c0(in * out / 2, 0xEE), c1(in * out / 2, 0xEE);
        for (uint64_t i = 0; i < in * out; ++i) full_b[i] = (uint8_t) (i * 7 + 3);
        tp2_split_cols(full_b.data(), in, out, SK::ColGdnOut, r0, r1, c0.data(), c1.data());
        auto want_col = [&](const std::vector<core::GdnRun>& runs, uint8_t* dst) {
            for (uint64_t r = 0; r < out; ++r) {
                uint64_t p = 0;
                for (const core::GdnRun& run : runs)
                    for (int64_t c = run.start; c < run.start + run.len; ++c) dst[r * (in / 2) + p++] = full_b[r * in + c];
            }
        };
        std::vector<uint8_t> w0(in * out / 2), w1(in * out / 2);
        want_col(r0, w0.data());
        want_col(r1, w1.data());
        check(std::memcmp(c0.data(), w0.data(), w0.size()) == 0 && std::memcmp(c1.data(), w1.data(), w1.size()) == 0,
              "a ColGdnOut tensor gathers each card's value-head column runs");
        // rank 0's first run is the first 8 value heads' 128 channels each: columns 0, 2048, 4096 blocks of 1024
        check(r0.size() == 3 && r0[0].start == 0 && r0[1].start == 2048 && r0[2].start == 4096 &&
                  r1[0].start == 1024 && r1[2].start == 5120,
              "the value-head runs step by the key-head count");
    }

    // ---- WeightTable::set_shape: the dims, the element count, and the optional data/bytes
    {
        core::WeightTable t;
        core::WeightTableFixture::put(t, "blk.0.attn_qkv.weight", 2560, 10240);
        check(t.set_shape("blk.0.attn_qkv.weight", 2560, 5120), "set_shape finds the row");
        const core::WeightRef* r = t.find("blk.0.attn_qkv.weight");
        check(r->ne0 == 2560 && r->ne1 == 5120 && r->elements == 2560 * 5120 && r->bytes == 2560 * 10240 * 4,
              "set_shape updates the dims and the count, keeps the bytes unless told");
        const int sentinel = 42;
        check(t.set_shape("blk.0.attn_qkv.weight", 2560, 5120, &sentinel, 999) && t.find("blk.0.attn_qkv.weight")->data ==
                  &sentinel && t.find("blk.0.attn_qkv.weight")->bytes == 999 &&
                  t.find("blk.0.attn_qkv.weight")->resident,
              "set_shape takes the new data and bytes");
        check(!t.set_shape("blk.9.nope.weight", 1, 1), "set_shape refuses a row the table does not hold");
    }

    // ---- what the pair placement refuses before it touches the file
    {
        core::LoadPlan reads;
        core::ModelFile mf;   // never opened: no section
        // (a) an unaligned sharded shape: 100 rows halve to 50, not a whole 128
        const char* bad = R"({"section": "dense_i8", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "scales_offset": 0, "in": 2560, "out": 100}}})";
        core::Json bm;
        DenseI8 b;
        check(core::parse_json(bad, std::strlen(bad), bm, err) && b.open(&bm, {"blk.0.attn_qkv.weight"}, err),
              "the bad record opens");
        core::WeightTable t0, t1;
        err.clear();
        check(!b.place_tp2_pair(mf, t0, nullptr, nullptr, t1, nullptr, nullptr, full, reads, err) &&
                  err.find("is not aligned") != std::string::npos,
              "an unaligned sharded shape is refused");
        // (b) an aligned tensor the tables do not hold
        err.clear();
        check(!d.place_tp2_pair(mf, t0, nullptr, nullptr, t1, nullptr, nullptr, full, reads, err) &&
                  err.find("missing from a weight table") != std::string::npos,
              "a tensor missing from a table is refused");
        // (c) every table row in place except ONE of the wrong shape
        auto fill = [](core::WeightTable& t) {
            core::WeightTableFixture::put(t, "blk.0.attn_qkv.weight", 2560, 10240);
            core::WeightTableFixture::put(t, "blk.0.attn_gate.weight", 2560, 6144);
            core::WeightTableFixture::put(t, "blk.0.ssm_out.weight", 6144, 2560);
            core::WeightTableFixture::put(t, "blk.3.attn_q.weight", 2560, 12288);
            core::WeightTableFixture::put(t, "blk.3.attn_output.weight", 6144, 2560);
            core::WeightTableFixture::put(t, "blk.0.ffn_gate_shexp.weight", 2560, 512);
            core::WeightTableFixture::put(t, "blk.0.ffn_down_shexp.weight", 512, 2560);
            core::WeightTableFixture::put(t, "blk.0.ffn_gate_inp.weight", 2560, 512);
            core::WeightTableFixture::put(t, "output_hc_down.weight", 256, 256);
        };
        core::WeightTable t2, t3;
        fill(t2);
        fill(t3);
        t3.set_shape("blk.0.attn_qkv.weight", 2560, 10239);   // one row of rank 1's table off by one
        err.clear();
        check(!d.place_tp2_pair(mf, t2, nullptr, nullptr, t3, nullptr, nullptr, full, reads, err) &&
                  err.find("shape mismatch") != std::string::npos,
              "a shape the tables do not hold is refused");
        // (d) every table row in place: the placement gets as far as the pack, which has no dense_i8 section
        err.clear();
        check(!d.place_tp2_pair(mf, t2, nullptr, nullptr, t2, nullptr, nullptr, full, reads, err) &&
                  err.find("the pack has no dense_i8 section") != std::string::npos,
              "a pack without the section is refused once the tables agree");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}