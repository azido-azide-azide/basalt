#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/program/image_loan.hpp"
#include "models/qwen4exp/cli/kv_batch.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "context.hpp"
#include "split_budget.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

namespace basalt::models::qwen4exp::generate {

int cache_fill(Context& context) {
    auto& o = *context.o;
    auto& split_at = *context.split_at;
    auto& multi_gpu = *context.multi_gpu;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& profile = *context.profile;
    auto& model_bytes = *context.model_bytes;
    auto& expert_total_bytes = *context.expert_total_bytes;
    auto& cuda0_fixed_bytes = *context.cuda0_fixed_bytes;
    auto& wt = *context.wt;
    auto& stages = *context.stages;
    auto& n_vocab = *context.n_vocab;
    auto& native_head = *context.native_head;
    auto& srcp = *context.srcp;
    auto& peer_prompt_bytes = context.peer_prompt_bytes;
    auto& xcache = *context.xcache;

    if (g.dense()) {   // no experts, no tier to fill
        uint64_t no_fill_bytes = 0;
        context.cache_fill_bytes = &no_fill_bytes;
        context.peer_split_bytes = [](int) -> int64_t { return 0; };
        context.peer_expert_room = []() -> uint64_t { return 0; };
        return token_path(context);
    }
    // ---- fill the tier from the profile.  This is the only place the plan is applied, and it runs
    // ONCE: with `slots` pairs and `slots` slots the cache is full when this returns, so the decode-time
    // admission finds no room and every non-profiled expert stays a CPU miss.  That is what makes the profile
    // the policy rather than a hint.
    int64_t prefilled = 0;
    uint64_t cache_fill_bytes = 0;   // what the GPU cache took from the profile (counted by its load phase)
    // The model's bytes against what the tiers will hold, from the same quantities the loader uses: the primary card
    // keeps its weights and the cache just sized, the peer card its free memory less its buffers and reserve, and the
    // RAM copy the room past the headroom.  With the file-backed modes the rest is read from the SSD (the default
    // arena mode was checked against the RAM above).
    // what the verify window's splits (the head by vocabulary, the GDN mixer by key head) load on the peer after its
    // expert tier is filled, when the GDN mixer split is taken; without it the head's peer rows fit in what the tier
    // leaves free
    auto peer_split_bytes = [&](int dev0) -> int64_t {
        const int64_t gs = basalt::core::Verifier::gs_peer_bytes(wt, g, dev0, o.peer_device);
        if (gs == 0) return 0;
        const int64_t hs = native_head.weights() != nullptr
            ? basalt::core::Verifier::hs_peer_bytes(native_head.row_bytes(), native_head.type(), n_vocab, g.n_embd,
                                                    basalt::models::qwen4exp::window_rows(o), dev0, o.peer_device) : 0;
        return hs + gs;
    };
    // what one peer card can hold of experts: its free memory less its tier's buffers and reserve
    auto card_room = [&](int dev, int cur) -> uint64_t {
        size_t pfree = 0, ptotal = 0;
        if (cudaSetDevice(dev) != cudaSuccess || basalt::core::gpu_mem_info(&pfree, &ptotal) != cudaSuccess) return 0;
        const uint64_t reserve = ((uint64_t) std::max(o.peer_reserve_mib, 128) << 20) +
                                 (dev == o.peer_device ? peer_prompt_bytes() : 0) +
                                 basalt::core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff) +
                                 (dev == o.peer_device ? (uint64_t) peer_split_bytes(cur) : 0);
        return (uint64_t) pfree > reserve ? (uint64_t) pfree - reserve : 0;
    };
    auto peer_expert_room = [&]() -> uint64_t {
        uint64_t room = 0;
        if (o.peer_device < 1) return 0;
        int cur = 0, count = 0;
        if (cudaGetDevice(&cur) != cudaSuccess || cudaGetDeviceCount(&count) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        for (int dev : o.peer_devices)   // (each card once: gpu names a card once)
            if (dev < count) room += card_room(dev, cur);
        (void) cudaSetDevice(cur);
        (void) cudaGetLastError();
        return room;
    };
    if (model_bytes > 0 && o.mmap_experts) {
        const auto free_ram = basalt::core::conversation_available_memory();
        if (free_ram) {
            uint64_t cache_bytes_now = 0;
            if (!profile.empty() && srcp != nullptr) {
                const int64_t n = xcache.per_layer_admission()
                                      ? (int64_t) profile.size()
                                      : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
                for (int64_t i = 0; i < n; ++i)
                    cache_bytes_now += basalt::kernels::cpu::expert_layout().blob_size(profile[(size_t) i].first, profile[(size_t) i].second);
            }
            cache_bytes_now = std::min(cache_bytes_now, expert_total_bytes);
            const uint64_t vram = cuda0_fixed_bytes + cache_bytes_now;
            uint64_t outside = expert_total_bytes - cache_bytes_now;   // the experts no cache on the primary holds
            uint64_t ram = basalt::core::ram_tier_room(
                o.resident_pin ? std::min(*free_ram, basalt::platform::pinnable_memory()) : *free_ram,
                std::max(o.resident_headroom, basalt::core::plan_reserve(basalt::platform::ram_reserve())), o.resident_pin);
            if (o.resident_cpu_experts && (o.resident_budget > 0 || o.resident_soft)) {
                const uint64_t margin = 256ull << 20;
                ram = ram > margin ? ram - margin : 0;
                if (o.resident_budget > 0) ram = std::min(ram, o.resident_budget);
            }
            // the peer tier holds experts too: what its card has free beyond its buffers and the reserve it leaves
            uint64_t peer_vram = peer_expert_room();
            peer_vram = std::min(peer_vram, outside);
            outside -= peer_vram;
            if (model_bytes > vram + peer_vram + ram) {
                ram = std::min(ram, outside);
                if (model_bytes > vram + peer_vram + ram)
                    basalt::log::warn("basalt", "model %.1f GiB, free VRAM + RAM %.1f GiB: the rest is read from "
                                         "the SSD while generating (slow)",
                                 (double) model_bytes / 1073741824.0,
                                 (double) (vram + peer_vram + ram) / 1073741824.0);
            }
        }
    }
    if (!profile.empty() && srcp != nullptr) {
        // per layer, a full layer skips only its own pairs - each layer takes its hottest experts until its range is
        // full
        const bool per_layer = xcache.per_layer_admission();
        const int64_t want = per_layer ? (int64_t) profile.size()
                                       : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        uint64_t fill_bytes = 0;
        uint64_t fill_total = 0;
        for (int64_t i = 0; i < want; ++i)
            fill_total += basalt::kernels::cpu::expert_layout().blob_size(profile[(size_t) i].first, profile[(size_t) i].second);
        cache_fill_bytes = fill_total;
        // the slots are handed out in profile order, then the blobs are read and copied together
        std::vector<std::pair<int32_t, int32_t>> fill_pairs;
        std::vector<int32_t> fill_slots;
        for (int64_t i = 0; i < want; ++i) {
            const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
            if (slot == basalt::core::kNotResident) {
                if (per_layer) continue;
                break;
            }
            fill_pairs.push_back(profile[(size_t) i]);
            fill_slots.push_back(slot);
            fill_bytes += basalt::kernels::cpu::expert_layout().blob_size(profile[(size_t) i].first, profile[(size_t) i].second);
        }
        if (!basalt::core::plan_cache_slots(*context.reads, *srcp, xcache, 0, fill_pairs.data(), fill_slots.data(),
                                            (int64_t) fill_pairs.size(), err)) {
            basalt::log::error("basalt generate", "the profile fill failed: %s", err.c_str());
            return 1;
        }
        prefilled += (int64_t) fill_pairs.size();
        // **AND ONE SLOT IS READ BACK AND COMPARED** once the pass has filled it.  A residency table that is right about
        // indices and wrong about bytes produces a plausible token, which is this project's most expensive failure mode;
        // the cache's own `verify_slot` is the check and it costs one blob-sized D2H at startup.
        if (prefilled > 0)
            context.after->push_back([&xcache, &profile, srcp](std::string& e) {
                const basalt::core::OnDevice on(0);
                return xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second),
                                          srcp->blob(profile[0].first, profile[0].second), e,
                                          (int64_t) basalt::kernels::cpu::expert_layout().blob_size(profile[0].first, profile[0].second));
            });
        basalt::log::info("basalt generate", "pre-filled %lld of %lld slots from the profile (%.0f MB, read in the start's "
                             "pass; slot 0 verified after it)",
                     (long long) prefilled, (long long) (per_layer ? xcache.slots() : want), (double) fill_bytes / 1e6);
    }

    for (size_t si = 0; si < stages.size(); ++si) {
        GpuStage& st = *stages[si];
        const auto& lay = basalt::kernels::cpu::expert_layout();
        const basalt::core::OnDevice on(st.dev);
        // Prepare this stage's cuBLAS handle and verify kernel tables before reading free VRAM, matching CUDA0.
        if (o.serve && o.prefill_chunk > 0 && !basalt::prefill::Gemm::prepare_handle(err))
            return fatal_start_error("layer split, CUDA" + std::to_string(st.dev) + ": " + err);
        if (o.serve) basalt::core::Verifier::prepare_device();

        size_t fb = 0, tb = 0;
        if (const cudaError_t e = basalt::core::gpu_mem_info(&fb, &tb); e != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::error("basalt generate", "layer split, CUDA%d free memory: %s", st.dev,
                               cudaGetErrorString(e));
            return 1;
        }

        const int rows = basalt::models::qwen4exp::window_rows(o);
        const size_t bk = si + 1;   // bslot_ss[0] is CUDA0's slots
        const bool slot_windows = !context.bslot_ss->empty() && cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident);
        const int stage_batch_slots = (slot_windows && bk < context.bslot_ss->size())
            ? (int) (*context.bslot_ss)[bk].size() : 0;
        const bool last = si + 1 == stages.size();
        const bool pf_borrow = *context.pf_borrow;
        const int64_t kv_floor = *context.kv_floor;

        std::vector<int64_t> stage_blobs;
        stage_blobs.reserve(st.profile.size());
        for (const auto& pr : st.profile) stage_blobs.push_back((int64_t) lay.blob_size(pr.first, pr.second));

        const int64_t min_chunk = o.prefill_auto ? 256 : explicit_loan_floor(o.prefill_chunk);
        const uint64_t min_pf_bytes = (o.serve && o.prefill_chunk > 0)
            ? basalt::prefill::Prefill::bytes_needed(g, st.ss, min_chunk) : 0;
        const MinCache mc = (o.serve && pf_borrow && !stage_blobs.empty())
            ? min_working_cache(stage_blobs, min_pf_bytes, o.prefill_auto, kMinLendPct)
            : MinCache{1, stage_blobs.empty() ? 0 : ((uint64_t) stage_blobs[0] + 255ull) / 256ull * 256ull, false};

        auto fill_for = [&](int64_t budget_bytes) {
            std::vector<int64_t> out;
            int64_t used = 0;
            for (const int64_t b0 : stage_blobs) {
                const int64_t b = (b0 + 255) / 256 * 256;
                if (used + b > budget_bytes) break;
                used += b;
                out.push_back(b0);
            }
            return out;
        };
        const basalt::core::NativeHead::Form st_form = st.head.loaded() ? st.head.form() : basalt::core::NativeHead::Form{};
        const basalt::core::WeightRef* st_wo = st.wt.find("output.weight");   // a stage without the head has no windows' logits
        const uint64_t verify_arena = o.serve && st_wo != nullptr ? basalt::core::Verifier::arena_bytes(
            g, st.head.loaded() ? &st_form : nullptr, st_wo->ne1, st.ss.k, st.ss.qsa_states[st.ss.qsa_primary()].max_cells, rows) : 0;
        st.window_arena_planned = verify_arena;
        // what this stage allocates after its cache, from the sizing functions that allocate it
        auto post_cache_bytes = [&]() -> uint64_t {
            StagePostCache spc;
            if (!o.serve) return 0;
            spc.verify_arena = verify_arena;
            spc.verify_copies = (*context.pipe_batch_want && si == 0) ? 2 : 1;   // chain B's own verifier
            if (stage_batch_slots > 0)
                spc.slots_arena = basalt::core::Verifier::slots_arena_bytes(g, st.ss.k, stage_batch_slots, rows);
            spc.start_runtime = serve::kStartRuntimeBytes;
            if (o.prefill_chunk > 0) spc.prompt_late = serve::kPromptLateBytes;
            if (o.prefill_chunk > 0 && (!pf_borrow || mc.holds_all))
                spc.prompt_own = basalt::prefill::Prefill::bytes_needed(
                    g, st.ss, o.prefill_auto ? 1024 : o.prefill_chunk);
            if (!o.no_pool && !profile.empty())
                spc.residency_table = (uint64_t) (g.n_layers * g.n_expert) * sizeof(int32_t);
            if (last) {
                spc.head_hist = serve::kHistSlots * sizeof(int32_t);
                spc.wide_sampler = basalt::kernels::sampler_wide_bytes((int) n_vocab);
            }
            if (o.batch >= 2 && stage_batch_slots > 0 && kv_floor <= 0)
                spc.batch_graphs = (uint64_t) (basalt::core::Verifier::batch_graph_count(rows) * kBatchGraphReservePerCount);
            spc.pin_map = context.pin_map_bytes > 0
                ? context.pin_map_bytes
                : (o.resident_cpu_experts && o.resident_pin ? basalt::core::pin_mapping_bytes(expert_total_bytes) : 0);
            return stage_post_cache_bytes(spc);
        };
        uint64_t post_b = 0;
        int64_t reserve_b = 0, room = 0;
        std::vector<int64_t> sized;
        auto plan_cache = [&]() {
            post_b = post_cache_bytes();
            reserve_b = (int64_t) o.vram_reserve_mib << 20;
            room = std::max<int64_t>((int64_t) fb - reserve_b - (int64_t) post_b, 0);
            sized = fill_for(room);
        };
        plan_cache();
        // chain B needs every expert of this stage's layers to have a slot; without them it goes off and its reserve goes back
        if (*context.pipe_batch_want && sized.size() < (size_t) (st.le - st.lb) * (size_t) g.n_expert) {
            chain_b_off(context, st.dev);
            plan_cache();
        }

        basalt::log::info("basalt generate", "layer split, CUDA%d: %.2f GiB free of %.2f, %d MiB reserved "
                             "(+%lld MiB for what loads after) -> %.2f GiB for experts (%zu slots)",
                          st.dev, (double) fb / 1073741824.0, (double) tb / 1073741824.0, o.vram_reserve_mib,
                          (long long) (post_b >> 20), (double) room / 1073741824.0, sized.size());

        // as CUDA0 (cache_size.cpp): the elastic KV's tail of this stage's sessions (--vram-elastic stays off under a split)
        if (kv_floor > 0) {
            int64_t tail = 0;
            auto add = [&](const basalt::core::SessionState& s) {
                tail += basalt::core::session_kv_bytes_for(s, s.max_cells) - basalt::core::session_kv_bytes_for(s, kv_floor);
            };
            add(st.ss);
            if (bk < context.bslot_ss->size())
                for (const auto& u : (*context.bslot_ss)[bk]) add(*u);
            // as CUDA0's tail (cache_size.cpp): the reserve and the window graphs' headroom come out of it, and the request
            // is rounded up to a granule
            st.cache.set_elastic_tail(basalt::program::kv_tail_bytes(
                std::max<int64_t>(0, tail), (int64_t) o.vram_reserve_mib << 20, slot_windows ? (int64_t) serve::kGraphHeadroom : 0,
                (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1)));
        }

        auto shrink_stage = [&](int64_t keep_bytes) -> bool {
            sized = fill_for(keep_bytes);
            return !sized.empty();
        };
        auto stage_cache_bytes = [&]() -> int64_t {
            int64_t b = 0;
            for (const int64_t s : sized) b += (s + 255) / 256 * 256;
            return b;
        };

        if (sized.empty()) {
            basalt::log::error("basalt generate", "layer split, CUDA%d expert cache: no room (%.2f GiB free, %d MiB "
                                 "reserved, %lld MiB for runtime buffers; needs at least %lld slots / %lld MiB). "
                                 "Set --vram-reserve-mib lower, use fewer slots (--max-running), a shorter context "
                                 "(--max-context), a smaller chunk (--prefill) or --kv nvfp4",
                               st.dev, (double) fb / 1073741824.0, o.vram_reserve_mib, (long long) (post_b >> 20),
                               (long long) mc.slots, (long long) (mc.bytes >> 20));
            return 1;
        }

        // Touch the opened cache and verify the reserve plus post-cache workspace remain free, matching CUDA0.
        const int64_t want_free = reserve_b + (int64_t) post_b;
        int failed = 0;
        int zero_reads = 0;
        for (int attempt = 0;; ++attempt) {
            if (!st.cache.open_sized(sized, g.n_layers, g.n_expert, err)) {
                if (failed < 8 && shrink_stage(stage_cache_bytes() / 4 * 3)) {
                    ++failed;
                    basalt::log::warn("basalt generate", "layer split, CUDA%d expert cache: %s; trying %zu slots",
                                      st.dev, err.c_str(), sized.size());
                    continue;
                }
                basalt::log::error("basalt generate", "layer split, CUDA%d expert cache: %s", st.dev, err.c_str());
                return 1;
            }
            if (attempt - failed >= 6) break;
            cudaMemset(st.cache.device_slot(0), 0, (size_t) st.cache.bytes());
            cudaDeviceSynchronize();
            size_t fb_after = 0, tb_after = 0;
            basalt::core::gpu_mem_info(&fb_after, &tb_after);
            for (int settle = 0; settle < 3 && (int64_t) fb_after < want_free - (64ll << 20); ++settle) {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                size_t fb2 = 0, tb2 = 0;
                basalt::core::gpu_mem_info(&fb2, &tb2);
                if (fb2 > fb_after) fb_after = fb2;
                else if (settle > 0) break;
            }
            const int64_t keep_bytes = stage_cache_shrink_bytes(st.cache.bytes(), (int64_t) fb_after, want_free, zero_reads);
            if (keep_bytes < 0) break;
            basalt::log::warn("basalt generate", "layer split, CUDA%d: only %lld MiB free once the slots are written "
                                 "(need %lld MiB for %d MiB reserve + %lld MiB runtime buffers); shrinking the expert cache",
                              st.dev, (long long) (fb_after >> 20), (long long) (want_free >> 20),
                              o.vram_reserve_mib, (long long) (post_b >> 20));
            st.cache.close();
            cudaDeviceSynchronize();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (!shrink_stage(keep_bytes)) {
                basalt::log::error("basalt generate", "layer split, CUDA%d expert cache: no room after settling "
                                     "(%lld MiB free, need %lld MiB for %d MiB reserve + %lld MiB runtime buffers). "
                                     "Set --vram-reserve-mib lower, use fewer slots (--max-running), a shorter context "
                                     "(--max-context), a smaller chunk (--prefill) or --kv nvfp4",
                                   st.dev, (long long) (fb_after >> 20), (long long) (want_free >> 20),
                                   o.vram_reserve_mib, (long long) (post_b >> 20));
                return 1;
            }
        }

        // Fail fast before place_start when this stage's cache is too small to lend a minimum prompt chunk and what is
        // free beside the reserve and the runtime buffers cannot hold the stage's own prompt buffers.
        if (o.serve && o.prefill_chunk > 0 && pf_borrow && !mc.holds_all && st.cache.slots() < mc.slots) {
            size_t fb_now = 0, tb_now = 0;
            if (basalt::core::gpu_mem_info(&fb_now, &tb_now) == cudaSuccess) {
                const uint64_t own_need = basalt::prefill::Prefill::bytes_needed(g, st.ss, min_chunk);
                const uint64_t need = (uint64_t) reserve_b + post_b + own_need;
                if ((uint64_t) fb_now < need) {
                    basalt::log::error("basalt generate", "layer split, CUDA%d: its %lld expert-cache slots are too few "
                                         "to lend a %lld-token prompt chunk (needs %lld slots / %lld MiB), and its own "
                                         "prompt buffers do not fit: %lld MiB free, %lld MiB needed (%d MiB reserve + "
                                         "%lld MiB runtime buffers + %lld MiB prompt buffers). Set --vram-reserve-mib "
                                         "lower, use fewer slots (--max-running), a shorter context (--max-context) or "
                                         "a smaller chunk (--prefill)",
                                       st.dev, (long long) st.cache.slots(), (long long) min_chunk,
                                       (long long) mc.slots, (long long) (mc.bytes >> 20),
                                       (long long) (fb_now >> 20), (long long) (need >> 20), o.vram_reserve_mib,
                                       (long long) (post_b >> 20), (long long) (own_need >> 20));
                    return 1;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        int64_t filled = 0;
        std::vector<std::pair<int32_t, int32_t>> stage_pairs;
        std::vector<int32_t> stage_slots;
        for (const auto& pr : st.profile) {
            if (filled >= st.cache.slots()) break;
            const int32_t slot = st.cache.admit(pr.first, pr.second);
            if (slot == basalt::core::kNotResident) break;
            stage_pairs.push_back(pr);
            stage_slots.push_back(slot);
            ++filled;
        }
        if (!basalt::core::plan_cache_slots(*context.reads, *srcp, st.cache, st.dev, stage_pairs.data(), stage_slots.data(),
                                            (int64_t) stage_pairs.size(), err)) {
            basalt::log::error("basalt generate", "layer split, CUDA%d profile fill failed: %s", st.dev, err.c_str());
            return 1;
        }
        if (filled == 0) {
            basalt::log::error("basalt generate", "layer split, CUDA%d expert cache: nothing filled", st.dev);
            return 1;
        }
        context.after->push_back([&st, srcp](std::string& e) {
            const basalt::core::OnDevice on(st.dev);
            if (st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                     srcp->blob(st.profile[0].first, st.profile[0].second), e,
                                     (int64_t) basalt::kernels::cpu::expert_layout().blob_size(st.profile[0].first, st.profile[0].second)))
                return true;
            e = "layer split, CUDA" + std::to_string(st.dev) + " expert cache: " + e;
            return false;
        });
        basalt::log::info("basalt generate", "layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                             "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified",
                     st.dev, (long long) st.lb, (long long) (st.le - 1), (long long) st.cache.slots(), st.cache.gib(),
                     (long long) filled, st.profile.size());
    }
    if (multi_gpu)
        basalt::log::info("basalt generate", "layer split: CUDA0 runs layers 0-%lld", (long long) (split_at[0] - 1));
    // the experts the stages' caches hold are on a GPU, so the RAM copy leaves them out
    for (const auto& stp : stages)
        for (const auto& pr : stp->profile)
            if (stp->cache.slot_of(pr.first, pr.second) >= 0)
                cache_fill_bytes += basalt::kernels::cpu::expert_layout().blob_size(pr.first, pr.second);

    // ---- TP=2: rank 1's cache.  Rank 0's dealt experts went in through the normal profile path above (`profile`
    // is rank 0's half of the deal and xcache is filled from it, slot 0 verified by the same after hook), so this
    // branch fills only rank 1.  The deal gives every expert WHOLE to the card it named, so the loader deals whole
    // blobs - the upstream sliced loader's shape (two pinned staging buffers x kBatch blobs, a persistent worker
    // pool, async H2D with per-buffer events, slot 0 verified against a fresh read) with each blob uploaded whole
    // to its owning rank, onto rank 1's stream.
    if (context.tp != nullptr && context.tp->active) {
        auto& tp = *context.tp;
        const auto& lay = basalt::kernels::cpu::expert_layout();
        // A2.5: with the RAM tier on (mmap + resident-cpu experts), tensor mode does NOT have to hold every
        // expert on its card — the cold experts live in the tier and the pool serves them on their deal
        // owner's rank.  Without the tier, the deal's whole-expert residency is still the invariant.
        const bool tier = o.mmap_experts && o.resident_cpu_experts;
        if (!tier && xcache.slots() < (int64_t) profile.size()) {
            basalt::log::error("basalt generate", "gpu-mode tensor: CUDA0 fits %lld of the %zu experts it must hold; lower "
                               "vram-reserve-mib, max-context or max-running", (long long) xcache.slots(), profile.size());
            return 1;
        }
        if (tier)
            basalt::log::info("basalt generate", "TP=2 tier: CUDA0 holds %lld of %zu experts, the cold experts are the "
                               "RAM tier's (pool-served on their deal owner's rank)",
                              (long long) xcache.slots(), profile.size());
        if (tp.profile.empty() || srcp == nullptr) {
            basalt::log::error("basalt generate", "TP=2 rank 1: no experts were dealt to it (or no expert source)");
            return 1;
        }
        const basalt::core::OnDevice on1(tp.dev);   // open_sized checks and allocates against THIS card
        std::vector<int64_t> sized;
        sized.reserve(tp.profile.size());
        uint64_t rank1_bytes = 0;
        if (tier) {
            // A2.5: rank 1 runs its OWN verify window + arena + prompt path — the peer-mode reserve model is the
            // wrong one for it: card_room's peer_prompt_bytes() is 0 under MXFP8 (the MXFP8 prefill runs on CUDA0
            // via staging, no MMQ path), so card_room reserves nothing for rank 1's prompt buffers, and its
            // 128-200 MiB peer reserve leaves no room for the window.  Mirror the proven sizing instead: rank 1's
            // cache leaves the same headroom rank 0's auto cache left free (the engine reserve + the runtime + the
            // window arena + the graphs + the first requests' buffers — the two cards are the same hardware), plus
            // the peer-card pieces rank 1 loads that rank 0's figure does not price: the GDN/head split rows and the
            // peer-serving overhead.  The cold experts are the tier's.
            //
            // A2.5: rank 1 runs its OWN verify window + arena.  The mirrored rank-0 reserve is priced for a rank that
            // borrows cache slots for its prompt path, so it does not carry rank 1's separate verify arena —
            // and under the tier the prompt path cannot borrow slots either, so its own chunk buffers plus the
            // window graph plus the arena must all fit in what the cache leaves.  Price the arena explicitly here
            // (the head1<=0 formula's arena term) and keep a margin slack for the prompt path's chunk buffers.
            constexpr int64_t kRank1Slack = 896ll << 20;   // was 640: margin for the prompt chunk buffers + window graph
            size_t pfree = 0, ptotal = 0;
            basalt::core::gpu_mem_info(&pfree, &ptotal);   // the current card is tp.dev (the OnDevice guard above)
            const basalt::core::WeightRef* r1_wo = tp.wt.find("output.weight");   // the old 5-arg arena_bytes priced from this; 0: no head, no arena
            const int64_t arena1 = (o.serve && r1_wo != nullptr)
                ? (int64_t) basalt::core::Verifier::arena_bytes(
                      g, nullptr, r1_wo->ne1, tp.ss.k, tp.ss.qsa_states[tp.ss.qsa_primary()].max_cells,
                      basalt::models::qwen4exp::window_rows(o))
                : 0;
            int64_t head1 = context.tp1_headroom;
            if (head1 <= 0)   // no auto sizing ran (an explicit --expert-cache): a conservative floor
                head1 = ((int64_t) o.vram_reserve_mib << 20) + 48ll * (1 << 20) + arena1;
            else
                head1 += arena1;   // price rank 1's own verify arena (not in the rank-0 mirror)
            int64_t room1 = (int64_t) pfree - head1 - kRank1Slack - peer_split_bytes(0) -
                            (int64_t) basalt::core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff);
            basalt::log::info("basalt generate", "TP=2 tier: rank 1 sizing: %.2f GiB free, headroom %lld MiB "
                               "(rank 0's reserve + %lld MiB verify arena) + %lld MiB slack + split + overhead "
                               "-> cache %lld MiB",
                              (double) pfree / 1073741824.0, (long long) (head1 >> 20),
                              (long long) (arena1 >> 20), (long long) (kRank1Slack >> 20),
                              (long long) (room1 >> 20));
            int64_t used = 0;
            for (const auto& pr : tp.profile) {
                const int64_t b = (int64_t) lay.blob_size(pr.first, pr.second);
                if (used + (b + 255) / 256 * 256 > room1) break;
                used += (b + 255) / 256 * 256;
                sized.push_back(b);
                rank1_bytes += (uint64_t) b;
            }
            if (sized.empty()) {
                basalt::log::error("basalt generate", "TP=2 rank 1 expert cache: no room for a single expert "
                                   "(%.2f GiB free less the %lld MiB headroom); lower vram-reserve-mib, max-context "
                                   "or max-running", (double) pfree / 1073741824.0, (long long) (head1 >> 20));
                return 1;
            }
            basalt::log::info("basalt generate", "TP=2 tier: rank 1 holds %zu of %zu experts (%.2f GiB); the cold "
                               "experts are the RAM tier's", sized.size(), tp.profile.size(),
                              (double) rank1_bytes / 1073741824.0);
        } else {
            for (const auto& pr : tp.profile) {
                sized.push_back((int64_t) lay.blob_size(pr.first, pr.second));
                rank1_bytes += lay.blob_size(pr.first, pr.second);
            }
        }
        if (!tp.cache.open_sized(sized, g.n_layers, g.n_expert, err)) {
            basalt::log::error("basalt generate", "TP=2 rank 1 expert cache: %s", err.c_str());
            return 1;
        }
        {
            // admit in profile order: slots are handed out in arrival order and `sized` sized them in the same
            // order, so profile[i] lands in the slot sized for it
            const int64_t n_exp = (int64_t) sized.size();
            std::vector<int32_t> slots1((size_t) n_exp);
            for (int64_t i = 0; i < n_exp; ++i) {
                slots1[(size_t) i] = tp.cache.admit(tp.profile[(size_t) i].first, tp.profile[(size_t) i].second);
                if (slots1[(size_t) i] == basalt::core::kNotResident) {
                    basalt::log::error("basalt generate", "TP=2 rank 1 cache admit failed at expert %lld/%lld",
                                       (long long) i, (long long) n_exp);
                    return 1;
                }
            }
            constexpr int kBatch = 16;
            const size_t stride = (size_t) lay.max_blob;   // one blob's room in a staging buffer (the widest)
            uint8_t* stage[2] = {nullptr, nullptr};
            cudaEvent_t ev[2] = {nullptr, nullptr};
            bool ok = true;
            for (int b = 0; b < 2 && ok; ++b)
                ok = cudaMallocHost(&stage[b], (size_t) kBatch * stride) == cudaSuccess;
            ok = ok && cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                basalt::log::error("basalt generate", "TP=2 rank 1 loader: failed to allocate pinned staging/events");
                return 1;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const int n_threads = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
            // Persistent worker pool: a batch's whole blobs are copied from the source into the pinned staging
            // buffer by the pool, then the batch goes to the card as one set of async copies on rank 1's stream.
            std::mutex mu;
            std::condition_variable cv_go, cv_done;
            int64_t cur_begin = 0, cur_cnt = 0;
            int cur_buf = 0, epoch = 0, done_workers = 0;
            bool stop = false;
            std::atomic<bool> copy_ok{true};
            std::vector<std::thread> workers;
            workers.reserve((size_t) n_threads);
            for (int tid = 0; tid < n_threads; ++tid) {
                workers.emplace_back([&, tid] {
                    int seen = 0;
                    for (;;) {
                        int64_t b0 = 0, cnt = 0;
                        int buf = 0;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_go.wait(lk, [&] { return stop || epoch != seen; });
                            if (stop) return;
                            seen = epoch;
                            b0 = cur_begin;
                            cnt = cur_cnt;
                            buf = cur_buf;
                        }
                        for (int64_t k = tid; k < cnt && copy_ok.load(std::memory_order_relaxed); k += n_threads) {
                            const auto [l, e] = tp.profile[(size_t) (b0 + k)];
                            const uint8_t* full = srcp->blob(l, e);
                            if (full == nullptr) {
                                copy_ok.store(false, std::memory_order_relaxed);
                                break;
                            }
                            std::memcpy(stage[buf] + (size_t) k * stride, full,
                                        (size_t) lay.blob_size(l, e));
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (++done_workers == n_threads) cv_done.notify_one();
                        }
                    }
                });
            }
            bool ev_live[2] = {false, false};
            for (int64_t i = 0, bi = 0; i < n_exp && ok; i += kBatch, ++bi) {
                const int buf = (int) (bi & 1);
                const int64_t cnt = std::min<int64_t>(kBatch, n_exp - i);
                // a buffer is reused two batches later: its last upload must have landed before the pool writes it again
                if (ev_live[buf] && cudaEventSynchronize(ev[buf]) != cudaSuccess) {
                    ok = false;
                    break;
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    cur_begin = i;
                    cur_cnt = cnt;
                    cur_buf = buf;
                    done_workers = 0;
                    ++epoch;
                }
                cv_go.notify_all();
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_done.wait(lk, [&] { return done_workers == n_threads; });
                }
                if (!copy_ok.load(std::memory_order_relaxed)) {
                    ok = false;
                    break;
                }
                for (int64_t k = 0; k < cnt && ok; ++k) {
                    const auto pr = tp.profile[(size_t) (i + k)];
                    const size_t nb = (size_t) lay.blob_size(pr.first, pr.second);
                    ok = cudaMemcpyAsync(tp.cache.device_slot(slots1[(size_t) (i + k)]),
                                         stage[buf] + (size_t) k * stride, nb, cudaMemcpyHostToDevice,
                                         tp.stream) == cudaSuccess;
                }
                ok = ok && cudaEventRecord(ev[buf], tp.stream) == cudaSuccess;
                ev_live[buf] = true;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_go.notify_all();
            for (auto& w : workers) w.join();
            ok = ok && cudaStreamSynchronize(tp.stream) == cudaSuccess;
            cudaEventDestroy(ev[0]);
            cudaEventDestroy(ev[1]);
            for (int b = 0; b < 2; ++b)
                if (stage[b]) cudaFreeHost(stage[b]);
            if (!ok) {
                basalt::log::error("basalt generate", "TP=2 rank 1 loader: upload failed");
                return 1;
            }
            tp.cache.note_filled(n_exp);
            cache_fill_bytes += rank1_bytes;   // what rank 1's card actually took, counted with rank 0's pass
            // **AND SLOT 0 IS READ BACK AND COMPARED** on rank 1 against a fresh read of the pack - the check the
            // profile path runs for rank 0's cache, on the other card
            {
                const auto [l0, e0] = tp.profile[0];
                std::vector<uint8_t> ref((size_t) lay.blob_size(l0, e0));
                if (!srcp->copy_blob(l0, e0, ref.data())) {
                    basalt::log::error("basalt generate", "TP=2 rank 1 verify: cannot read slot 0 source");
                    return 1;
                }
                if (!tp.cache.verify_slot(slots1[0], ref.data(), err, (int64_t) lay.blob_size(l0, e0))) {
                    basalt::log::error("basalt generate", "TP=2 rank 1 verify_slot: %s", err.c_str());
                    return 1;
                }
            }
            const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            size_t fb0 = 0, tb0 = 0, fb1 = 0, tb1 = 0;
            {
                const basalt::core::OnDevice on0(0);
                basalt::core::gpu_mem_info(&fb0, &tb0);
            }
            basalt::core::gpu_mem_info(&fb1, &tb1);
            basalt::log::info("basalt generate",
                              "TP=2 MoE dealt & uploaded %lld whole experts (%.2f GiB) to CUDA%d in %.2fs (%.1f GB/s); "
                              "slot 0 verified on both ranks (rank 1 here, rank 0's with the start's pass); free VRAM "
                              "CUDA0 %.2f GiB, CUDA%d %.2f GiB",
                              (long long) n_exp, (double) rank1_bytes / 1073741824.0, tp.dev, load_s,
                              (double) rank1_bytes / 1e9 / std::max(load_s, 1e-6), tp.dev,
                              (double) fb0 / 1073741824.0, tp.dev, (double) fb1 / 1073741824.0);
        }
    }
    context.cache_fill_bytes = &cache_fill_bytes;
    context.peer_split_bytes = peer_split_bytes;
    context.peer_expert_room = peer_expert_room;
    return token_path(context);
}

}
