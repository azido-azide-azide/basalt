// src/models/qwen35/loaded_tp.cpp - the tensor pair's load path: per-card slice fragments as LoadItems (the loader's
// threading, progress and staging unchanged; on_range is a host-only callback and device slices need none), rank 1's
// half-width model + attach_tp in attach(), and the pair's room gates. Split from loaded.cpp for the 1000-line cap.
#include "models/qwen35/loaded.hpp"

namespace basalt::models::qwen35 {

// defined in loaded.cpp
uint64_t weight_bytes(const TensorInfo& t);
program::VramReserve vram_reserve(const model::LoadRequest& req);

namespace {

// Whether a tensor-parallel card holds `name`: every card holds a slice of every layer; rank 0 alone holds the head,
// the final norm and the drafter (the card that samples).
bool on_card_tp(const std::string& name, const dense::Options& o, int rank) {
    if (name.starts_with("blk.")) return true;
    return rank == 0 && (name.starts_with("output") || (o.drafter == dense::Drafter::Block && name.starts_with("dflash.")) ||
                         (o.drafter == dense::Drafter::Mtp && name.starts_with("mtp.")));
}

}  // namespace

// the pair's refusals and the two card plans: what --tp does not run, and the geometry each card loads under.
bool Loaded::tp_gates(const model::LoadRequest& req, const dense::Geometry& g, const dense::Options& o, bool want_mtp,
                      std::string& err) {
    if (req.sessions > 1) {   // the pair's boot guard, the flag-level one's sibling: a programmatic load
                              // asks for the pair's sessions by the same rule
        err = "qwen35: --tp runs one session at a time (the pair's windows are pair-wide); leave the slots at 1";
        return false;
    }
    if (req.diag_split_at) {
        err = "qwen35: --tp and --diag-split-at do not mix (a layer split and a card split are different cuts)";
        return false;
    }
    if (want_mtp) {   // its history (mtp_chunk) and draft passes (mtp_window) run the drafter's layer
                      // through prod_add, which posts exchanges only rank 0 queues - the pair would
                      // wedge on the first settled window (forward's prod_add, the session's settle)
        err = "qwen35: --tp does not run the MTP drafter yet (its draft passes post exchanges only rank 0 queues)";
        return false;
    }
    // the block drafter runs on rank 0 alone (its weights are rank-0 tensors and its kernels post no
    // exchanges); the pair's verify windows carry its candidates through both cards' bodies
    if (o.vision) {
        err = "qwen35: --tp does not run --vision yet";
        return false;
    }
    if (const std::string tperr = dense::tp::check(g, 2); !tperr.empty()) {
        err = "qwen35: " + tperr;
        return false;
    }
    tp_plan0_ = dense::tp::rank_plan(g, 2, 0, err);
    if (!err.empty()) return false;
    tp_plan1_ = dense::tp::rank_plan(g, 2, 1, err);
    if (!err.empty()) return false;
    tp_dev1_ = req.gpus.cards.size() > 1 ? req.gpus.cards[1].device : 1;
    return true;
}

// rank 1's slices of every layer, on its own card (tp_plan_ swapped so the shared read paths cut for rank 1)
bool Loaded::load_tp_rank1(const GgufFile& gg, const dense::Geometry& g, dense::Weights& peer_w, std::string& err) {
    bool ok = true;
    {
        const core::OnDevice on(tp_dev1_);
        const dense::tp::RankPlan* keep = tp_plan_;
        tp_plan_ = &*tp_plan1_;
        for (int il = 0; ok && il < g.n_layers; ++il) {
            dense::Layer P;
            P.kind = g.kinds[(size_t) il];
            ok = layer(gg, g, il, P, err);
            if (ok) peer_w.layers[(size_t) il] = P;
        }
        tp_plan_ = keep;
    }
    return ok;
}

// rank 0's session and scratch rooms, on the card whose free memory is real now (the plan's own gate)
bool Loaded::tp_headroom(const model::LoadRequest& req, const dense::Options& o, const dense::BlockDrafter& dflash,
                         uint64_t free_b, std::string& err) {
    const uint64_t reserve0 = (uint64_t) vram_reserve(req).mib << 20;
    const dense::Geometry& g0 = tp_plan0_->geom;
    // rank 0's session prices its drafter: the block ring is made per session on the head card, so the headroom
    // gate counts it; with the KV pool one conversation of the whole context backs the cells
    const uint64_t full_s0 = dense::session_bytes(g0, o.max_context, false, o.kv_format(), o.kv_resident, 0, 0);
    const uint64_t need0 = dense::shared_bytes(g0, o.max_context, o.sessions, o.kv_format(), o.kv_resident) +
                           (o.kv_pool ? full_s0 : (uint64_t) o.sessions * full_s0) +
                           (o.drafter == dense::Drafter::Block ? (uint64_t) o.sessions * dense::block_session_bytes(g0, dflash) : 0);
    if (need0 + reserve0 + (512ull << 20) > free_b) {
        err = "qwen35: rank 0 needs " + std::to_string((unsigned long long) (need0 >> 20)) +
              " MiB of session room on CUDA0, " + std::to_string((unsigned long long) (free_b >> 20)) +
              " MiB are free; lower --max-context or --max-running";
        return false;
    }
    return true;
}

// the tensor pair's rank 1: its model now that its slices have landed, its room gate, then the mailbox
model::Result Loaded::attach_tp_pair(const model::LoadRequest& req) {
    const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20;
    const int dev1 = tp_dev1_;
    dense::Options o = tp_o0_;
    o.drafter = dense::Drafter::None;
    o.draft = false;
    o.vision = false;
    o.mmproj = {};
    // The peer's session keeps its cells and state whole: the KV pool's on-demand backing runs through the
    // main session's kv_back alone, so a pooled peer's elastic regions would never be backed and its state
    // would be written into unmapped VA. The rank-1 room gate below already prices the whole non-pooled
    // session (need1), which is what this makes the session build.
    o.kv_pool = false;
    dense::Weights w1 = std::move(peer_w1_);
    w1.embd = w0_embd_;    // the pointer rank 0 reads (mapped host memory where the mapping took, its VRAM copy
                           // otherwise): rank 1's plan carries the same one, as the pair's prompt pass runs on rank 0
    w1.head = w0_head_;    // rank 1 never reads it; its type keeps the product plans alike
    dense::ModelPtr peer;
    std::string err;
    {
        const core::OnDevice on(dev1);
        peer = dense::make_model(tp_plan1_->geom, w1, o, err);
    }
    if (!peer) {
        if (err.empty()) err = "qwen35: rank 1's model failed to build";
        return {model::Status::Error, err};
    }
    // rank 1's session and scratch rooms, on the card whose free memory is real now
    size_t free1 = 0, total1 = 0;
    {
        const core::OnDevice on(dev1);
        basalt::core::gpu_mem_info(&free1, &total1);
    }
    const dense::Geometry& g1 = tp_plan1_->geom;
    const uint64_t need1 = dense::shared_bytes(g1, o.max_context, o.sessions, o.kv_format(), o.kv_resident) +
                           (uint64_t) o.sessions * dense::session_bytes(g1, o.max_context, false, o.kv_format(), o.kv_resident, 0, 0);
    if (need1 + reserve + (512ull << 20) > free1) {
        return {model::Status::Error, "qwen35: rank 1 needs " + std::to_string((unsigned long long) (need1 >> 20)) +
                " MiB of session room on CUDA" + std::to_string(dev1) + ", " +
                std::to_string((unsigned long long) (free1 >> 20)) + " MiB are free; lower --max-context or --max-running"};
    }
    // one whole prompt chunk's residual rows is the widest exchange payload (dense's kChunk)
    if (std::string e2; !dense::attach_tp(*model_, std::move(peer), dev1, 4096, e2))
        return {model::Status::Error, e2};
    return {};
}

// the pair's rank 1 slice shapes: which pack tensor suffixes cut, and how
std::optional<Loaded::TpSlice> Loaded::tp_slice_for(const std::string& name, const dense::tp::RankPlan& p,
                                                    const dense::Geometry& g) {
    if (!name.starts_with("blk.")) return {};
    const int64_t H = g.n_embd, AQ = (int64_t) g.n_head * g.head_dim, KV = (int64_t) g.n_kv * g.head_dim;
    const int64_t C = g.conv_channels(), VD = g.value_width(), HV = g.gdn_v_heads, FF = g.n_ff;
    const auto suf = [&](const char* e) { return name.size() >= strlen(e) && name.compare(name.size() - strlen(e), strlen(e), e) == 0; };
    if (suf("attn_qkv.weight")) return TpSlice{p.qkv_rows(), false, C, H};
    if (suf("ssm_conv1d.weight")) return TpSlice{p.qkv_rows(), false, C, g.gdn_conv};
    if (suf("attn_gate.weight")) return TpSlice{p.v_rows(g.gdn_state), false, VD, H};
    if (suf("ssm_alpha.weight") || suf("ssm_beta.weight")) return TpSlice{p.v_rows(1), false, HV, H};
    if (suf("ssm_dt.bias") || suf("ssm_a")) return TpSlice{p.v_rows(1), false, HV, 1};
    if (suf("ssm_out.weight")) return TpSlice{p.out_cols(), true, H, VD};
    if (suf("attn_q.weight")) return TpSlice{p.q_rows(), false, 2 * AQ, H};
    if (suf("attn_k.weight") || suf("attn_v.weight")) return TpSlice{p.kv_rows(), false, KV, H};
    if (suf("attn_output.weight")) return TpSlice{p.o_cols(), true, H, AQ};
    if (suf("ffn_gate.weight") || suf("ffn_up.weight")) return TpSlice{p.ffn_rows(), false, FF, H};
    if (suf("ffn_down.weight")) return TpSlice{p.ffn_cols(), true, H, FF};
    return {};
}

// the bytes a card's slice of `t` takes, 256-byte aligned as weight_bytes does (an uncuttable shape counts
// whole: the reserve is generous and the upload's error is the honest one)
uint64_t Loaded::tp_slice_bytes(const TensorInfo& t, const dense::tp::RankPlan& p) const {
    const auto sl = tp_slice_for(t.name, p, *g_full_);
    if (!sl) return weight_bytes(t);
    const auto frags = dense::tp::payload_fragments(t.type, sl->rows, sl->n_cols, sl->runs, sl->cols);
    if (frags.empty()) return weight_bytes(t);
    return (dense::tp::shard_bytes(frags) + 255) & ~(uint64_t) 255;
}

// `t`'s fragments to device memory `dst` on the current device, each read in the start's one pass
void Loaded::queue_slice(const GgufFile& gg, const TensorInfo& t, const std::vector<dense::tp::Frag>& frags, void* dst) {
    int dev = 0;
    cudaGetDevice(&dev);
#ifdef _WIN32
    // Heavily fragmented TP tensors (>= 32 pieces, i.e. the column-parallel matrices) are read once whole into
    // a RAM buffer, sliced for both ranks in memory, then copied over H2D (IlazCode's WDDM fix: the ~40 MB/s
    // of per-fragment reads became one ~410 MB/s sequential pass, 9.5x cold load).  Linux/NVMe reads TP slices
    // fine per fragment (~32 s), so the staging stays Windows-only; BASALT_TP_NO_STAGE_LOAD (set, non-empty)
    // escapes it.
    const char* no_stage = std::getenv("BASALT_TP_NO_STAGE_LOAD");
    const bool staging_off = no_stage != nullptr && *no_stage != '\0';
    if (!staging_off && tp_plan_ != nullptr && queue_to_ == &plan_ && frags.size() >= 32) {
        const int rank = tp_plan_->rank;
        if (rank == 0 || rank == 1) {
            const uint64_t full_bytes = tensor_payload_bytes(t);
            const uint64_t slice_bytes = dense::tp::shard_bytes(frags);
            StagedTpSlice& s = tp_staged_[t.name];
            if (s.buf == nullptr) {
                const uint64_t alloc_b = (full_bytes + 4095ull) & ~4095ull;
                s.buf = static_cast<uint8_t*>(platform::alloc_aligned(static_cast<size_t>(alloc_b), 4096));
                if (s.buf != nullptr) {
                    s.file_off = gg.data_start() + t.offset;
                    s.full_bytes = full_bytes;
                    s.alloc_bytes = alloc_b;
                } else {
                    tp_staged_.erase(t.name);
                }
            }
            if (s.buf != nullptr && s.dst[rank] == nullptr && s.total[1 - rank] + slice_bytes <= s.alloc_bytes) {
                s.total[rank] = slice_bytes;
                s.dst[rank] = dst;
                s.dev[rank] = dev;
                s.frags[rank] = frags;
                return;
            }
        }
    }
#endif
    for (const dense::tp::Frag& f : frags) {
        core::LoadItem it;
        it.file = queue_to_ == &plan_ ? plan_file_ : stage_file_;
        it.off = gg.data_start() + t.offset + f.src;
        it.bytes = f.len;
        it.dev = (char*) dst + f.dst;
        it.device = dev;
        queue_to_->add(it);
    }
}

// a tensor's card slice on the current device
void* Loaded::upload_slice(const GgufFile& gg, const TensorInfo& t, const TpSlice& sl, std::string& err) {
    const auto frags = dense::tp::payload_fragments(t.type, sl.rows, sl.n_cols, sl.runs, sl.cols);
    if (frags.empty()) {
        err = "qwen35: " + t.name + " is not a shape a card slice can cut";
        return nullptr;
    }
    const uint64_t total = dense::tp::shard_bytes(frags);
    void* d = take(total, t.name, err);
    if (!d) return nullptr;
    queue_slice(gg, t, frags, d);
    dev_bytes_ += total;
    return d;
}

// two BF16 tensors' card slices in one buffer, the first then the second
const uint16_t* Loaded::bf16_pair_slice(const GgufFile& gg, const TensorInfo& ta, const TensorInfo& tb, const TpSlice& sl,
                                        std::string& err) {
    const auto frags = dense::tp::payload_fragments(kTypeBf16, sl.rows, sl.n_cols, sl.runs, sl.cols);
    if (frags.empty()) {
        err = "qwen35: " + ta.name + " is not a shape a card slice can cut";
        return nullptr;
    }
    const uint64_t half = dense::tp::shard_bytes(frags);
    void* d = take(2 * half, ta.name, err);
    if (!d) return nullptr;
    uint64_t at = 0;
    for (const TensorInfo* t : {&ta, &tb}) {
        queue_slice(gg, *t, frags, (char*) d + at);
        at += half;
    }
    dev_bytes_ += 2 * half;
    return (const uint16_t*) d;
}

// One allocation on the current device for every tensor this card holds, slices counted (on_card_tp's).
bool Loaded::reserve_block_tp(const GgufFile& gg, const dense::Options& o, int rank, const dense::tp::RankPlan& p, std::string& err) {
    uint64_t bytes = 0;
    for (const TensorInfo& t : gg.tensors())
        if (on_card_tp(t.name, o, rank)) bytes += tp_slice_bytes(t, p);
    return carve_block(gg, bytes, err);
}

bool Loaded::carve_block(const GgufFile&, uint64_t bytes, std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    Block& b = blocks_[dev];
    if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        blocks_.erase(dev);
        err = "qwen35: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB of weights on CUDA" +
              std::to_string(dev);
        return false;
    }
    b.size = bytes;
    return true;
}

void Loaded::tp_stage_reads() {
#ifdef _WIN32
    if (tp_staged_.empty()) return;
    // Sort the buffered tensors by file offset for one sequential read pass.
    std::vector<StagedTpSlice*> list;
    list.reserve(tp_staged_.size());
    for (auto& [name, s] : tp_staged_) list.push_back(&s);
    std::sort(list.begin(), list.end(),
              [](const StagedTpSlice* a, const StagedTpSlice* b) { return a->file_off < b->file_off; });
    for (StagedTpSlice* s : list) {
        core::LoadItem rd;
        rd.file = plan_file_;
        rd.off = s->file_off;
        rd.bytes = s->full_bytes;
        rd.host = s->buf;
        rd.count = 0;   // the progress bar counts the rounds[1] device copies instead
        plan_.add(rd);
        for (int r = 0; r < 2; ++r) {
            if (s->dst[r] == nullptr || s->total[r] == 0) continue;
            core::LoadItem cp;
            cp.from = s->buf + (r == 1 ? s->total[0] : 0);
            cp.bytes = s->total[r];
            cp.dev = s->dst[r];
            cp.device = s->dev[r];
            plan_.add(cp);
        }
    }
    plan_.after_reads([this](std::string& step_err) -> bool {
        // After the disk pass, all buffers are repacked in RAM into tight per-rank slices.
        std::vector<StagedTpSlice*> items;
        uint64_t max_packed = 0;
        for (auto& [name, s] : tp_staged_) {
            items.push_back(&s);
            max_packed = std::max(max_packed, s.total[0] + s.total[1]);
        }
        if (items.empty() || max_packed == 0) return true;
        const size_t nw = std::min<size_t>(8, items.size());
        std::vector<std::vector<uint8_t>> tmps(nw);
        try {
            for (auto& v : tmps) v.resize(static_cast<size_t>(max_packed));
        } catch (const std::exception&) {
            step_err = "qwen35: out of host memory while repackaging TP slices";
            return false;
        }
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        auto worker = [&](size_t tid) {
            std::vector<uint8_t>& tmp = tmps[tid];
            for (;;) {
                const size_t idx = next.fetch_add(1);
                if (idx >= items.size()) break;
                StagedTpSlice* s = items[idx];
                if (s->dst[0] != nullptr) dense::tp::gather_payload(s->buf, s->frags[0], tmp.data());
                if (s->dst[1] != nullptr)
                    dense::tp::gather_payload(s->buf, s->frags[1], tmp.data() + s->total[0]);
                std::memcpy(s->buf, tmp.data(), static_cast<size_t>(s->total[0] + s->total[1]));
                std::vector<dense::tp::Frag>().swap(s->frags[0]);
                std::vector<dense::tp::Frag>().swap(s->frags[1]);
            }
        };
        for (size_t t = 1; t < nw; ++t) pool.emplace_back(worker, t);
        worker(0);
        for (auto& th : pool) th.join();
        return true;
    });
#endif
}

#ifdef _WIN32
// Free the temporary TP-slice RAM buffers after the weights land, or before a new plan.
void Loaded::free_tp_load_scratch() {
    for (auto& [name, s] : tp_staged_) {
        if (s.buf != nullptr) platform::free_aligned(s.buf);
        s.buf = nullptr;
    }
    tp_staged_.clear();
}
#endif

}  // namespace basalt::models::qwen35
