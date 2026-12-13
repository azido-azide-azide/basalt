// src/models/qwen4exp/load/dense_i8.cpp - see dense_i8.hpp.
#include "dense_i8.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

namespace basalt::models::qwen4exp {
namespace {

/// The name after `blk.<l>.` (empty for anything else - a tensor outside every layer is never a projection).
std::string tensor_suffix(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return {};
    const size_t dot = name.find('.', 4);
    return dot == std::string::npos ? std::string{} : name.substr(dot + 1);
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

}  // namespace

bool DenseI8::place(const basalt::core::ModelFile& mf, basalt::core::WeightTable& wt, uint8_t* block, int64_t lb, int64_t le,
                    bool outside, int dev, void* q8_1, basalt::core::LoadPlan& reads, std::string& err) const {
    const basalt::core::FileRange r = mf.range(section_);
    if (r.empty()) {
        err = "dense_i8: the pack has no " + section_ + " section";
        return false;
    }
    const int file = reads.file(r.path);
    for (const Placed& p : place_plan(lb, le, outside)) {
        const Tensor& t = *p.t;
        const basalt::core::WeightRef* ref = wt.find(t.name);
        if (ref == nullptr) {
            err = "dense_i8: " + t.name + " is in the dense index but not in the weight table";
            return false;
        }
        if (ref->ne0 != (int64_t) t.in || ref->ne1 != (int64_t) t.out || t.in % 128 != 0 || t.out % 128 != 0) {
            err = "dense_i8: " + t.name + " is " + std::to_string(t.out) + " x " + std::to_string(t.in) + " in the index, " +
                  std::to_string(ref->ne1) + " x " + std::to_string(ref->ne0) + " in the model";
            return false;
        }
        uint8_t* codes = block + p.at;
        uint8_t* scales = codes + t.codes_bytes();
        basalt::core::LoadItem c;
        c.file = file;
        c.off = r.offset + t.offset;
        c.bytes = t.in * t.out;
        c.dev = codes;
        c.device = dev;
        reads.add(c);
        basalt::core::LoadItem sc = c;
        sc.off = r.offset + t.scales_offset;
        sc.bytes = t.out * 4;
        sc.dev = scales;
        reads.add(sc);
        wt.set_i8(t.name, codes, scales);
        // decode reads the same copy as a native matrix of the int8-row form, the scales right after the codes
        if (q8_1 != nullptr && basalt::core::NativeDense::projection_name(t.name) &&
            !wt.set_native(t.name, codes, basalt::kernels::kNativeI8Row, q8_1)) {
            err = "dense_i8: " + t.name + " also has GGUF blocks loaded";
            return false;
        }
    }
    return true;
}

DenseI8::ShardKind DenseI8::shard_kind_of(const std::string& name) {
    const std::string s = tensor_suffix(name);
    if (s == "attn_qkv.weight") return ShardKind::RowGdnQkv;
    if (s == "attn_gate.weight") return ShardKind::RowGdnGate;
    if (s == "ssm_out.weight") return ShardKind::ColGdnOut;
    if (s == "attn_q.weight" || s == "attn_k.weight" || s == "attn_v.weight" ||
        s == "ffn_gate_shexp.weight" || s == "ffn_up_shexp.weight")
        return ShardKind::RowHalf;
    if (s == "attn_output.weight" || s == "ffn_down_shexp.weight") return ShardKind::ColHalf;
    return ShardKind::Replicate;
}

void DenseI8::sharded_dims(const DenseI8::Tensor& t, DenseI8::ShardKind k, uint64_t& in_sub, uint64_t& out_sub) {
    switch (k) {
        case ShardKind::RowHalf:
        case ShardKind::RowGdnQkv:
        case ShardKind::RowGdnGate:
            in_sub = t.in;          // every row of the slice keeps its full width...
            out_sub = t.out / 2;    // ... it owns half the rows
            break;
        case ShardKind::ColHalf:
        case ShardKind::ColGdnOut:
            in_sub = t.in / 2;
            out_sub = t.out;
            break;
        case ShardKind::Replicate:
            in_sub = t.in;
            out_sub = t.out;
            break;
    }
}

basalt::core::ModelGeometry tp2_geometry(const basalt::core::ModelGeometry& g_full) {
    basalt::core::ModelGeometry g = g_full;
    g.ssm_k_heads = g_full.ssm_k_heads / 2;
    g.ssm_v_heads = g_full.ssm_v_heads / 2;
    g.ssm_conv_channels = 2 * g.ssm_k_heads * g.ssm_state_size + g.ssm_v_heads * g.ssm_state_size;
    g.ssm_value_dim = g.ssm_v_heads * g.ssm_state_size;
    g.n_head = g_full.n_head / 2;
    g.n_head_kv = g_full.n_head_kv / 2;
    g.shared_ff = g_full.n_ff / 2;   // the shared expert halves with the rest; the routed n_ff does not
    return g;
}

uint64_t DenseI8::bytes_tp2(const basalt::core::ModelGeometry& /*g_full*/) const {
    uint64_t total = 0;
    for (const Tensor& t : t_) {
        uint64_t in_sub = 0, out_sub = 0;
        sharded_dims(t, shard_kind_of(t.name), in_sub, out_sub);
        total += align_up(in_sub * out_sub, kAlign) + align_up(out_sub * 4, kAlign);
    }
    return total;
}

void tp2_split_cols(const uint8_t* full, uint64_t in, uint64_t out, DenseI8::ShardKind kind,
                    const std::vector<basalt::core::GdnRun>& runs0, const std::vector<basalt::core::GdnRun>& runs1,
                    uint8_t* col0, uint8_t* col1) {
    if (kind == DenseI8::ShardKind::ColGdnOut) {
        // the out projection's columns are value-head channels: gather each rank's head runs, one column at a time
        basalt::core::gdn_gather_cols(full, (int64_t) out, (int64_t) in, 1, 1, runs0, col0);
        basalt::core::gdn_gather_cols(full, (int64_t) out, (int64_t) in, 1, 1, runs1, col1);
        return;
    }
    const uint64_t half = in / 2;
    for (uint64_t row = 0; row < out; ++row) {
        std::memcpy(col0 + row * half, full + row * in, (size_t) half);
        std::memcpy(col1 + row * half, full + row * in + half, (size_t) half);
    }
}

bool DenseI8::place_tp2_pair(const basalt::core::ModelFile& mf, basalt::core::WeightTable& wt0, uint8_t* block0,
                             void* q8_1_0, basalt::core::WeightTable& wt1, uint8_t* block1, void* q8_1_1,
                             const basalt::core::ModelGeometry& g_full, basalt::core::LoadPlan& reads,
                             std::string& err) const {
    if (t_.empty()) return true;   // native-fallback pack: no int8 copies to shard (weights.cpp skips the block anyway)
    // ---- validate every tensor's sharded shape and both tables BEFORE touching the file, so a bad pack
    // refuses before any read is queued
    std::vector<std::pair<uint64_t, uint64_t>> dims(t_.size());   // (codes bytes, scales bytes) per tensor
    for (size_t i = 0; i < t_.size(); ++i) {
        const Tensor& t = t_[i];
        const ShardKind kind = shard_kind_of(t.name);
        uint64_t in_sub = 0, out_sub = 0;
        sharded_dims(t, kind, in_sub, out_sub);
        if (in_sub % 128 != 0 || out_sub % 128 != 0 || (in_sub * out_sub) % kAlign != 0) {
            err = "dense_i8 (tp2): " + t.name + " sharded shape " + std::to_string(out_sub) + " x " +
                  std::to_string(in_sub) + " is not aligned";
            return false;
        }
        dims[i] = {align_up(in_sub * out_sub, kAlign), align_up(out_sub * 4, kAlign)};
        for (basalt::core::WeightTable* wt : {&wt0, &wt1}) {
            const basalt::core::WeightRef* ref = wt->find(t.name);
            if (ref == nullptr) {
                err = "dense_i8 (tp2): " + t.name + " is missing from a weight table";
                return false;
            }
            if (ref->ne0 != (int64_t) t.in || ref->ne1 != (int64_t) t.out) {
                err = "dense_i8 (tp2): " + t.name + " shape mismatch";
                return false;
            }
        }
    }

    const basalt::core::FileRange r = mf.range(section_);
    if (r.empty()) {
        err = "dense_i8 (tp2): the pack has no " + section_ + " section";
        return false;
    }
    const int file = reads.file(r.path);
    FILE* fp = std::fopen(r.path.c_str(), "rb");
    if (fp == nullptr) {
        err = "dense_i8 (tp2): cannot open " + r.path;
        return false;
    }

    // the two cards' GDN head slices: rank 0 the first kh/2 key heads, rank 1 the last ones
    const basalt::core::GdnHeadSlice sl0{(int) g_full.ssm_k_heads, (int) g_full.ssm_v_heads,
                                         (int) g_full.ssm_state_size, 0, (int) (g_full.ssm_k_heads / 2)};
    const basalt::core::GdnHeadSlice sl1{(int) g_full.ssm_k_heads, (int) g_full.ssm_v_heads,
                                         (int) g_full.ssm_state_size, (int) (g_full.ssm_k_heads / 2),
                                         (int) (g_full.ssm_k_heads / 2)};
    const std::vector<basalt::core::GdnRun> qkv_runs[2] = {basalt::core::gdn_qkv_runs(sl0),
                                                           basalt::core::gdn_qkv_runs(sl1)};
    const std::vector<basalt::core::GdnRun> vh_runs[2] = {basalt::core::gdn_vhead_runs(sl0, g_full.ssm_state_size),
                                                          basalt::core::gdn_vhead_runs(sl1, g_full.ssm_state_size)};
    basalt::core::WeightTable* wts[2] = {&wt0, &wt1};
    uint8_t* blocks[2] = {block0, block1};
    void* q8s[2] = {q8_1_0, q8_1_1};

    std::vector<uint8_t> raw, halves[2];
    uint64_t at = 0;
    for (size_t i = 0; i < t_.size(); ++i) {
        const Tensor& t = t_[i];
        const ShardKind kind = shard_kind_of(t.name);
        uint64_t in_sub = 0, out_sub = 0;
        sharded_dims(t, kind, in_sub, out_sub);
        const uint64_t cb = dims[i].first, sb = dims[i].second;
        const bool col = (kind == ShardKind::ColHalf || kind == ShardKind::ColGdnOut);

        if (col) {
            // read the FULL tensor once, split on the host, upload each half's codes directly to its card
            const size_t full_bytes = (size_t) (t.in * t.out);
            const size_t sub_bytes = (size_t) (in_sub * out_sub);
            raw.resize(full_bytes);
            halves[0].resize(sub_bytes);
            halves[1].resize(sub_bytes);
            if (fseeko(fp, (off_t) (r.offset + t.offset), SEEK_SET) != 0 ||
                std::fread(raw.data(), 1, full_bytes, fp) != full_bytes) {
                std::fclose(fp);
                err = "dense_i8 (tp2): failed reading column-sliced tensor " + t.name;
                return false;
            }
            tp2_split_cols(raw.data(), t.in, t.out, kind, vh_runs[0], vh_runs[1], halves[0].data(),
                           halves[1].data());
            for (int rank = 0; rank < 2; ++rank) {
                uint8_t* codes = blocks[rank] + at;
                cudaSetDevice(rank);
                if (cudaMemcpy(codes, halves[rank].data(), sub_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaSetDevice(0);
                    std::fclose(fp);
                    err = "dense_i8 (tp2): cudaMemcpy failed for " + t.name;
                    return false;
                }
                // both ranks keep the FULL [out] row scales: a column half's partial dot product still needs
                // every row's scale to stay exact
                basalt::core::LoadItem sc;
                sc.file = file;
                sc.off = r.offset + t.scales_offset;
                sc.bytes = t.out * 4;
                sc.dev = codes + cb;
                sc.device = rank;
                reads.add(sc);
            }
            cudaSetDevice(0);
        } else {
            for (int rank = 0; rank < 2; ++rank) {
                uint8_t* codes = blocks[rank] + at;
                uint8_t* scales = codes + cb;
                if (kind == ShardKind::Replicate) {
                    basalt::core::LoadItem c;
                    c.file = file;
                    c.off = r.offset + t.offset;
                    c.bytes = t.in * t.out;
                    c.dev = codes;
                    c.device = rank;
                    reads.add(c);
                    basalt::core::LoadItem sc = c;
                    sc.off = r.offset + t.scales_offset;
                    sc.bytes = t.out * 4;
                    sc.dev = scales;
                    reads.add(sc);
                } else if (kind == ShardKind::RowHalf) {
                    const uint64_t r0 = rank == 0 ? 0 : out_sub;
                    basalt::core::LoadItem c;
                    c.file = file;
                    c.off = r.offset + t.offset + r0 * t.in;
                    c.bytes = out_sub * t.in;
                    c.dev = codes;
                    c.device = rank;
                    reads.add(c);
                    basalt::core::LoadItem sc = c;
                    sc.off = r.offset + t.scales_offset + r0 * 4;
                    sc.bytes = out_sub * 4;
                    sc.dev = scales;
                    reads.add(sc);
                } else {
                    // a GDN row tensor: one item per head run, packed in run order
                    const auto& runs = (kind == ShardKind::RowGdnQkv) ? qkv_runs[rank] : vh_runs[rank];
                    uint64_t dst_row = 0;
                    for (const basalt::core::GdnRun& run : runs) {
                        basalt::core::LoadItem c;
                        c.file = file;
                        c.off = r.offset + t.offset + (uint64_t) run.start * t.in;
                        c.bytes = (uint64_t) run.len * t.in;
                        c.dev = codes + dst_row * t.in;
                        c.device = rank;
                        reads.add(c);
                        basalt::core::LoadItem sc = c;
                        sc.off = r.offset + t.scales_offset + (uint64_t) run.start * 4;
                        sc.bytes = (uint64_t) run.len * 4;
                        sc.dev = scales + dst_row * 4;
                        reads.add(sc);
                        dst_row += (uint64_t) run.len;
                    }
                }
            }
        }

        for (int rank = 0; rank < 2; ++rank) {
            uint8_t* codes = blocks[rank] + at;
            uint8_t* scales = codes + cb;
            wts[rank]->set_shape(t.name, (int64_t) in_sub, (int64_t) out_sub);
            wts[rank]->set_i8(t.name, codes, scales);
            if (q8s[rank] != nullptr && basalt::core::NativeDense::projection_name(t.name) &&
                !wts[rank]->set_native(t.name, codes, basalt::kernels::kNativeI8Row, q8s[rank])) {
                std::fclose(fp);
                err = "dense_i8 (tp2): " + t.name + " also has GGUF blocks loaded";
                return false;
            }
        }
        at += cb + sb;
    }

    std::fclose(fp);
    return true;
}

bool tp2_shard_arena_weights(basalt::core::WeightTable& wt, const basalt::core::ModelGeometry& g_full, int rank, int dev,
                             void*& out_buf, std::string& err) {
    out_buf = nullptr;
    const basalt::core::GdnHeadSlice sl{(int) g_full.ssm_k_heads, (int) g_full.ssm_v_heads,
                                        (int) g_full.ssm_state_size,
                                        rank * (int) (g_full.ssm_k_heads / 2), (int) (g_full.ssm_k_heads / 2)};
    const std::vector<basalt::core::GdnRun> qkv_runs = basalt::core::gdn_qkv_runs(sl);
    const std::vector<basalt::core::GdnRun> vh_runs = basalt::core::gdn_vhead_runs(sl, 1);

    struct SliceJob {
        std::string name;
        const basalt::core::WeightRef* ref;
        const std::vector<basalt::core::GdnRun>* runs;
        size_t row_bytes;
        int64_t new_ne0;
        int64_t new_ne1;
        uint64_t dst_off;
        uint64_t dst_bytes;
    };
    std::vector<SliceJob> jobs;
    uint64_t total = 0;

    auto add_job = [&](const std::string& name, const std::vector<basalt::core::GdnRun>& runs, bool is_1d) -> bool {
        const basalt::core::WeightRef* ref = wt.find(name);
        if (ref == nullptr || ref->data == nullptr) {
            err = "tp2_shard_arena_weights: missing " + name;
            return false;
        }
        const size_t eb = (ref->kind == basalt::core::WeightKind::F32) ? 4u : 2u;
        const int64_t sub_len = basalt::core::gdn_runs_len(runs);
        const size_t row_bytes = is_1d ? eb : (size_t) ref->ne0 * eb;
        const uint64_t dst_bytes = (uint64_t) sub_len * (uint64_t) row_bytes;
        jobs.push_back({name, ref, &runs, row_bytes, is_1d ? sub_len : ref->ne0, is_1d ? ref->ne1 : sub_len,
                        total, dst_bytes});
        total += align_up(dst_bytes, 256);
        return true;
    };

    for (int64_t l = 0; l < g_full.n_layers; ++l) {
        if (basalt::core::is_qsa_layer(g_full, l)) continue;   // QSA layers have no GDN arena weights
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!add_job(p + "ssm_conv1d.weight", qkv_runs, false) ||
            !add_job(p + "ssm_alpha.weight", vh_runs, false) ||
            !add_job(p + "ssm_beta.weight", vh_runs, false) ||
            !add_job(p + "ssm_a", vh_runs, true) ||
            !add_job(p + "ssm_dt.bias", vh_runs, true))
            return false;
    }

    if (total == 0) return true;
    cudaSetDevice(dev);
    if (cudaMalloc(&out_buf, (size_t) total) != cudaSuccess) {
        cudaSetDevice(0);
        err = "tp2_shard_arena_weights: cudaMalloc failed (" + std::to_string(total) + " B)";
        return false;
    }
    uint8_t* base = static_cast<uint8_t*>(out_buf);
    for (const SliceJob& j : jobs) {
        uint8_t* dst = base + j.dst_off;
        const uint8_t* src = static_cast<const uint8_t*>(j.ref->data);
        uint64_t off = 0;
        for (const basalt::core::GdnRun& run : *j.runs) {
            const size_t n = (size_t) run.len * j.row_bytes;
            if (cudaMemcpy(dst + off, src + (size_t) run.start * j.row_bytes, n, cudaMemcpyDeviceToDevice) !=
                cudaSuccess) {
                cudaFree(out_buf);
                out_buf = nullptr;
                cudaSetDevice(0);
                err = "tp2_shard_arena_weights: D2D memcpy failed for " + j.name;
                return false;
            }
            off += n;
        }
        wt.set_shape(j.name, j.new_ne0, j.new_ne1, dst, j.dst_bytes);
    }
    cudaDeviceSynchronize();
    cudaSetDevice(0);
    return true;
}

bool tp2_shard_native(basalt::core::WeightTable& wt, const basalt::core::ModelGeometry& g_full, int rank,
                      std::string& err) {
    using namespace basalt::core;
    const int HK = (int) g_full.ssm_k_heads, HV = (int) g_full.ssm_v_heads, S = (int) g_full.ssm_state_size;
    if (rank != 0 && rank != 1) {
        err = "tp2_shard_native: rank " + std::to_string(rank);
        return false;
    }
    if (HK <= 0 || HV <= 0 || S <= 0 || HK % 2 != 0 || HV % 2 != 0) {
        err = "tp2_shard_native: GDN heads " + std::to_string(HK) + "/" + std::to_string(HV) + " do not halve";
        return false;
    }
    const GdnHeadSlice sl{HK, HV, S, rank * HK / 2, HK / 2};
    // snapshot the names: overwrite_native mutates the table under all()
    std::vector<std::string> names;
    for (const auto& kv : wt.all()) names.push_back(kv.first);
    size_t sliced = 0;
    uint64_t half_total = 0;
    std::vector<uint8_t> full, half;
    for (const std::string& name : names) {
        const DenseI8::ShardKind kind = DenseI8::shard_kind_of(name);
        if (kind == DenseI8::ShardKind::Replicate) continue;
        const WeightRef* ref = wt.find(name);
        // a row served from elsewhere (an int8 copy, the head) has no native block to slice
        if (ref == nullptr || ref->native_data == nullptr) continue;
        const int type = ref->native_type;
        const int64_t in = ref->ne0, out = ref->ne1;
        const int64_t l = DenseI8::layer_of(name);
        const bool qsa = l >= 0 && is_qsa_layer(g_full, l);
        std::vector<GdnRun> runs;
        int64_t in_sub = 0, out_sub = 0;
        bool columns = false;
        switch (kind) {
            case DenseI8::ShardKind::RowGdnQkv:
                if (qsa) continue;
                runs = gdn_qkv_runs(sl);
                in_sub = in;
                out_sub = gdn_runs_len(runs);
                break;
            case DenseI8::ShardKind::RowGdnGate:
                if (qsa) continue;
                runs = gdn_vhead_runs(sl, S);
                in_sub = in;
                out_sub = gdn_runs_len(runs);
                break;
            case DenseI8::ShardKind::RowHalf:
                runs.push_back(GdnRun{rank * (out / 2), out / 2});
                in_sub = in;
                out_sub = out / 2;
                break;
            case DenseI8::ShardKind::ColGdnOut:
                if (qsa) continue;
                runs = gdn_vhead_runs(sl, S);
                if (in % 256 != 0 || gdn_runs_len(runs) != in / 2 || !gdn_slice_aligned(sl, 256)) {
                    err = "tp2_shard_native: " + name + " value-head column runs do not fit the 256-block split";
                    return false;
                }
                in_sub = in / 2;
                out_sub = out;
                columns = true;
                break;
            case DenseI8::ShardKind::ColHalf:
                if (in % 512 != 0 || (in / 2) % 256 != 0) {
                    err = "tp2_shard_native: " + name + " columns do not divide into 256-blocks";
                    return false;
                }
                runs.push_back(GdnRun{rank * (in / 2), in / 2});
                in_sub = in / 2;
                out_sub = out;
                columns = true;
                break;
            default:
                continue;
        }
        // the geometry must halve exactly: a row kind owns half the rows, a column kind half the columns
        if ((columns ? in_sub != in / 2 : out_sub != out / 2) || out % 2 != 0 || in % 2 != 0) {
            err = "tp2_shard_native: " + name + " does not halve at the TP=2 geometry (" + std::to_string(out) + " x " +
                  std::to_string(in) + ")";
            return false;
        }
        const size_t row_bytes = (size_t) basalt::kernels::native_mmvq_weight_bytes(type, (int) in, 1);
        if (row_bytes == 0 || out_sub <= 0 || in_sub <= 0) {
            err = "tp2_shard_native: " + name + " has no usable shape (type " + std::to_string(type) + ")";
            return false;
        }
        if (columns && row_bytes % (size_t) (in / 256) != 0) {
            err = "tp2_shard_native: " + name + " type " + std::to_string(type) + " does not block into 256-column groups";
            return false;
        }
        const size_t full_bytes = row_bytes * (size_t) out;
        full.resize(full_bytes);
        if (device_copy(full.data(), ref->native_data, full_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "tp2_shard_native: " + name + " download failed";
            return false;
        }
        half.resize(full_bytes / 2);
        if (columns)
            gdn_gather_cols(full.data(), out, in, 256, row_bytes / (size_t) (in / 256), runs, half.data());
        else
            gdn_gather_rows(full.data(), row_bytes, runs, half.data());
        void* dev_half = nullptr;
        if (cudaMalloc(&dev_half, half.size()) != cudaSuccess) {
            err = "tp2_shard_native: " + name + " half allocation failed";
            return false;
        }
        if (device_copy(dev_half, half.data(), half.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "tp2_shard_native: " + name + " upload failed";
            return false;
        }
        if (!wt.overwrite_native(name, dev_half, type, in_sub, out_sub, (uint64_t) half.size())) {
            err = "tp2_shard_native: " + name + " rebind failed";
            return false;
        }
        ++sliced;
        half_total += half.size();
    }
    basalt::log::info("basalt generate", "TP=2 rank %d: native-sharded %zu projection tensors (%.0f MiB of halves)",
                      rank, sliced, (double) half_total / 1048576.0);
    return true;
}

}  // namespace basalt::models::qwen4exp
