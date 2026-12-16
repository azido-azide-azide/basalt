#include "common.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/model/tp_link.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <string>

namespace basalt::core {
using namespace verify_detail;

uint64_t Verifier::batch_graph_charge() const {
    const auto count = std::count_if(exec_bm_.begin(), exec_bm_.end(), [](const auto& entry) { return entry.second != nullptr; });
    return (uint64_t) count * kBatchGraphBytes;
}

bool Verifier::wait_commit_slots_self(std::string& err) {
    if (!commit_slots_pending_) return true;
    const OnDevice on_device(device_);
    commit_slots_pending_ = false;
    if (commit_pending_) {
        commit_pending_ = false;
        if (cudaStreamWaitEvent(cs_, commit_done_, 0) != cudaSuccess) { err = "verify: batch commit join failed"; return false; }
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
    return true;
}

bool Verifier::stage_batch(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0,
                           std::string& err) {
    using namespace basalt::kernels;
    if (!commit_flush(err)) return false;
    if (!wait_commit_slots_self(err)) return false;
    if (early_) { err = "verify: commit_early committed a window the session never kept"; return false; }
    int R = 0;
    for (int s = 0; s < S; ++s) R += lens != nullptr ? lens[s] : 1;
    if (S < 1 || S > max_t_ || R < S || R > max_t_) {
        err = "verify: batch rows out of range (init_slots)";
        return false;
    }
    for (int s = 0; s < S; ++s) {
        bool dup = false;
        for (int u = 0; u < s; ++u) dup = dup || slots[u] == slots[s];
        if (slots[s] < 0 || slots[s] >= (int) slots_.size() || dup || (lens != nullptr && lens[s] < 1)) {
            err = "verify: a batch segment's slot is out of range or twice, or its length is empty";
            return false;
        }
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (basalt::kernels::wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int s = 0; s < S; ++s)
        if (pos0[s] < 0 || pos0[s] + (lens != nullptr ? lens[s] : 1) > slots_[(size_t) slots[s]]->max_cells) {
            err = "verify: slot " + std::to_string(slots[s]) + " runs past its context";
            return false;
        }
    // a row count's graphs are captured by its first window, with room made for them first (they are never warmed). The
    // room can send experts out of the cache, which turns the window from the zero-doorbell graph to the doorbell one: the
    // graph is chosen again after it, the doorbell graph's room made in turn, and the choice made last (#1566)
    const auto room_for = [&] {
        if (!refresh_ar(err)) return false;
        const int rb = batch_graph_rows(R);
        if (!graph_room || (exec_bm_[bkey(rb)] != nullptr && commit_bm_[rb] != nullptr && commit_gm_[rb] != nullptr)) return true;
        if (graph_room(kBatchGraphBytes, err)) return true;
        err.clear();   // the cache cannot give more: a row count that has not run lately gives up its graphs instead
        return evict_batch_graph(rb);
    };
    if (!room_for() || !room_for()) return false;
    if (!refresh_ar(err)) return false;
    const int Rb = batch_graph_rows(R);
    if (!capture_batch(Rb, err) || !capture_commit_batch(Rb, err)) return false;
    bm_used_[Rb] = ++bm_tick_;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    const int64_t CB = 2 + max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const bool do_ple = ss_->ple.ready() && ple_stage() && tp_rank_ != 1;
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < kQsaSegMaxRows + kVerifyMaxT; ++t) h_qseg_[t] = QsaSeg{-1, 0, 0, 0};   // unused until set
    for (int sg = 0, r0 = 0; sg < S; ++sg) {
        const int n = lens != nullptr ? lens[sg] : 1;
        const SessionState& sx = *slots_[(size_t) slots[sg]];
        int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
        h_qseg_[kQsaSegMaxRows + sg] = QsaSeg{slots[sg], r0, n, 0};
        int32_t* c = h_commitb_ + (size_t) slots[sg] * CB;   // the commit's rows, all kept until commit_slots says less
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < CB - 2; ++j) c[2 + j] = j < n ? (int32_t) (pos0[sg] + j) : -1;
        for (int j = 0; j < n; ++j) {
            const int t = r0 + j;
            const int64_t pos = pos0[sg] + j;
            h_tok_[t] = tokens[t];
            qsa_step_fill(h_step_ + t * kStepCount, pos, s);
            const int32_t rope_pos = (int32_t) pos + ((size_t) slots[sg] < slot_rope_off_.size() ? slot_rope_off_[(size_t) slots[sg]] : 0);
            for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
            for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
            for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
            if (do_ple) {
                ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
            }
            h_qseg_[t] = QsaSeg{slots[sg], r0, n, 0};
            SegRow& e = h_segb_[t];   // the state of layer 0 of the slot's session
            e.gdn = (float*) ((uintptr_t) sx.gdn_state - (uintptr_t) sx.gdn_ord0 * gdn_floats * sizeof(float));
            e.row0 = r0; e.j = j; e.n = n; e.n_keep = n; e.slot = slots[sg]; e.pos = (int32_t) pos;
            e.tree_parent = nullptr;   // a chain, not a tree
            last_rows_[t] = slots[sg];
            last_tokens_[t] = tokens[t];
            last_pos_b_[t] = pos;
        }
        h_segf_[sg] = h_segb_[r0];   // the segment's first row (n_keep: commit_slots_begin sets it)
        last_seg_slot_[sg] = slots[sg];
        last_seg_len_[sg] = n;
        r0 += n;
    }
    for (int t = R; t < Rb; ++t) {   // masked padding rows: valid token/pos for dense/MoE, slot -1 so GDN/QSA/PLE skip them
        h_tok_[t] = 0;
        int32_t* st = h_step_ + t * kStepCount;
        st[kStepPos] = 0;
        st[kStepNKv] = 0;
        st[kStepNBid] = -1;
        st[kStepWidth] = 0;
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = 0;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = 0;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = 0;
        h_segb_[t] = SegRow{};
        h_segb_[t].j = 1;
        h_segb_[t].slot = -1;
    }
    for (int sg = S; sg < segf_cap_; ++sg) { h_segf_[sg] = SegRow{}; h_segf_[sg].j = 1; }   // no segment: its blocks exit
    ple_defer_n_ = 0;
    if (do_ple && Rb > R) std::fill(h_ple_ + (size_t) R * (size_t) g.n_embd, h_ple_ + (size_t) Rb * (size_t) g.n_embd, 0.0f);
    if (do_ple && ar_on() && lb_ == 0) {   // gathered once the graph is launched (run_slot_segs)
        ple_defer_keys_.assign(ple_rows, ple_rows + (size_t) R * PLE_N_HEADS);
        ple_defer_n_ = (size_t) R;
    } else if (do_ple && !ss_->ple.table->gather_batch(ple_rows, (size_t) R, h_ple_, err)) return false;
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    if (lb_ == 0)
        for (Verifier* v = next_; v != nullptr; v = v->next_)
            if (v->lb_ > 0 && v->h_flag_ != nullptr) *(volatile uint32_t*) (v->h_flag_ + 12) = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = R;
    last_cap_ = Rb;
    in_place_run_ = -1;
    last_nseg_ = S;
    last_batch_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slot_segs_one(const int* rows, const int* lens, int S, const int32_t* tokens, const int64_t* pos,
                                 PoolMultiFn pool, void* user, int32_t* out, std::string& err) {
    using namespace basalt::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    if (gs_live_ && !gs_move(false, err)) return false;
    gs_split_ = false;
    if (!stage_batch(rows, lens, S, tokens, pos, err)) return false;
    const int R = last_t_;   // the window's rows
    if (tp_peer_ != nullptr) {
        {
            const OnDevice on1(tp_peer_->device_);
            if (!tp_peer_->stage_batch(rows, lens, S, tokens, pos, err)) return false;
        }
        order_after_commit();
        if (wait_ev_ != nullptr) {
            cudaEvent_t wv = wait_ev_;
            wait_ev_ = nullptr;
            if (cudaStreamWaitEvent(cs_, wv, 0) != cudaSuccess) {
                err = std::string("verify: batch wait event: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        set_head_keep(batch_head_keep(R));
        if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
        const Clock::time_point run0 = Clock::now();
        {
            const OnDevice on1(tp_peer_->device_);
            tp_peer_->order_after_commit();
            if (tp_peer_->h_plan_err_ != nullptr) *(volatile uint32_t*) tp_peer_->h_plan_err_ = 0;
            const cudaError_t le1 = cudaGraphLaunch(tp_peer_->exec_bm_[tp_peer_->bkey(tp_peer_->last_cap_)], tp_peer_->cs_);
            if (le1 != cudaSuccess) {
                err = std::string("verify: batch launch (tp2 rank 1): ") + cudaGetErrorString(le1);
                return false;
            }
            (void) cudaStreamQuery(tp_peer_->cs_);
        }
        const cudaError_t le0 = cudaGraphLaunch(exec_bm_[bkey(last_cap_)], cs_);
        if (le0 != cudaSuccess) {
            tp_peer_->release_gpu_waits(5000);
            err = std::string("verify: batch launch (tp2 rank 0): ") + cudaGetErrorString(le0);
            return false;
        }
        (void) cudaStreamQuery(cs_);
        if (ple_defer_n_ > 0) {
            const size_t n = ple_defer_n_;
            ple_defer_n_ = 0;
            if (!ss_->ple.table->gather_batch(ple_defer_keys_.data(), n, h_ple_, err)) {
                ar_handoff();
                tp_peer_->ar_handoff();
                (void) cudaStreamSynchronize(cs_);
                { const OnDevice on1(tp_peer_->device_); (void) cudaStreamSynchronize(tp_peer_->cs_); }
                return false;
            }
            std::memcpy(tp_peer_->h_ple_, h_ple_, (size_t) last_cap_ * (size_t) g.n_embd * sizeof(float));
        }
        ar_handoff();
        tp_peer_->ar_handoff();
                // (12-16 v13, t_9850e417) instrumentation: unconditional prints around the window's
        // launch path. v12's hand-off print never appeared although the window ran with the
        // patched binary - the stall is PRE-launch (wait_ev_ / commit_done_ stream wait), not
        // after it. Prints every window; no logic change, the +12 raise below is v12's, unchanged.
        if (tp_rank_ == 0) {
            static bool once13 = false;
            if (!once13) {
                once13 = true;
                std::fprintf(stderr, "v13 ENTER run_slot_segs_one R=%d S=%d wait_ev=%p "
                                 "commit_pending=%d\n", R, S,
                                 (void*) wait_ev_,
                                 commit_pending_ ? 1 : 0);
                std::fflush(stderr);
            }
        }
        if (tp_rank_ != 1 && !ar_on() && ((volatile uint32_t*) h_flag_)[12] == 0u) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
            *(volatile uint32_t*) (h_flag_ + 12) = 1;
            *(volatile uint32_t*) (tp_peer_->h_flag_ + 12) = 1;
        }
        if (tp_rank_ == 0) {
            std::fprintf(stderr,
                "v13 HANDOFF reached: ar_on=%d words own=%u/%u/%u peer=%u/%u/%u\n",
                ar_on() ? 1 : 0,
                ((volatile uint32_t*) h_flag_)[0], ((volatile uint32_t*) h_flag_)[8],
                ((volatile uint32_t*) h_flag_)[12],
                ((volatile uint32_t*) tp_peer_->h_flag_)[0],
                ((volatile uint32_t*) tp_peer_->h_flag_)[8],
                ((volatile uint32_t*) tp_peer_->h_flag_)[12]);
            std::fflush(stderr);
        }
        if (!sample_rows(R, err, false)) return false;