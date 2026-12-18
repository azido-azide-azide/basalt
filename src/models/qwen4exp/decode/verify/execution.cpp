#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "common.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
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
#include <cmath>
#include <cstdio>
#include <unistd.h>
#include <cstring>
#include <string>
#include <utility>
#include <cstdlib>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

// v73 DIAG (t_9850e417): env-gated top-5 dump of one head-logits row beside its picked token.
static void v73_dump(const char* tag, const float* logits_row, int n_vocab, int32_t picked) {
    static const bool on = std::getenv("BASALT_V73_DUMP") != nullptr;
    static int left = 80;
    if (!on || left <= 0) return;
    std::vector<float> v((size_t) n_vocab);
    if (cudaMemcpy(v.data(), logits_row, (size_t) n_vocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    int top[5] = {0, 0, 0, 0, 0};
    int nt = 0;
    for (int i = 0; i < n_vocab; ++i) {
        int j = nt < 5 ? nt++ : 4;
        while (j > 0 && v[top[j - 1]] < v[i]) { top[j] = top[j - 1]; --j; }
        top[j] = i;
    }
    std::fprintf(stderr, "v73 %s pick=%d top:", tag, picked);
    for (int i = 0; i < nt; ++i) std::fprintf(stderr, " %d(%.2f)", top[i], v[top[i]]);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    --left;
}


void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t rope_pos = (int32_t) (pos0 + t) + solo_rope_off_;
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) (h_flag_ + 8) = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

// One window through every stage: all of them launch first (a later stage's graph waits on the hand-off flag its
// predecessor's graph raises), then the host serves each stage's rings in turn.  Stages that share a card (a split's
// reference with both on CUDA0, --diag-gpu-same) launch each once the one before has ended: a later stage's wait for
// the hand-off would hold the card its predecessor's layers need, and the window would never reach its first ring.
bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    const std::function<void()> served = std::move(served_hook_);
    served_hook_ = nullptr;
    if (tp_peer_ != nullptr) {
        {
            const OnDevice on0(device_);
            if (!refresh_ar(err)) return false;
            if (!capture(T, err) || !capture_commit(err)) return false;
        }
        {
            const OnDevice on1(tp_peer_->device_);
            if (!tp_peer_->refresh_ar(err)) return false;
            if (!tp_peer_->capture(T, err) || !tp_peer_->capture_commit(err)) return false;
        }
        set_head_keep(T <= basalt::model::TpSync::kHeadMaxT ? head_keep() : 0);
        // B stopgap (12-14): both serving kernels launch FIRST — each on its own idle card — before either
        // window graph.  The old order served device 1 only after tp_peer_->run_begin had already enqueued
        // rank-1's graph there: the cooperative launch raced the graph's SM acquisition ("too many blocks in
        // cooperative launch", intermittent), and a full-card serving kernel launched first on device 0
        // starved rank-0's graph (deterministic layer-0 hang).  Hoisting puts each cooperative grid on an
        // idle card; dm-peer-blocks < auto leaves SMs for the graphs.
        dm_hoisted_ = false;
        tp_peer_->dm_hoisted_ = false;
        // Match the device context the old flow had at dm_begin entry: run_begin started under
        // OnDevice(verifier's own device), so dm_sync ran there before the launch switched to pdev.
        {
            const OnDevice on(tp_peer_->device_);
            if (!tp_peer_->hoist_peer_serving(err)) {
                tp_peer_->release_gpu_waits(5000);
                return false;
            }
        }
        {
            const OnDevice on(device_);
            if (!hoist_peer_serving(err)) {
                release_gpu_waits(5000);
                tp_peer_->release_gpu_waits(5000);
                return false;
            }
        }
        if (!tp_peer_->run_begin(T, tokens, pos0, err)) {
            tp_peer_->release_gpu_waits(5000);
            return false;
        }
        if (!run_begin(T, tokens, pos0, err)) {
            release_gpu_waits(5000);
            tp_peer_->release_gpu_waits(5000);
            return false;
        }
        // TP2 doorbell graph: both ranks ring concurrently and each device waits on
        // its own host plan flags, so the host must serve both rings in ONE
        // non-blocking loop.  Sequential serving would deadlock: a rank parked on
        // the TP all-reduce waits for its peer to reach the layer, while the peer's
        // device spins on a host flag nobody raises.  In AR/zero-doorbell mode
        // serve_poll returns 1 immediately and this collapses to the old path.
        {
            std::string err_tp;
            for (;;) {
                const int r0 = serve_poll(pool, user, err);
                const int r1 = tp_peer_->serve_poll(pool, user, err_tp);
                if (r0 < 0 || r1 < 0) {
                    release_gpu_waits(5000);
                    tp_peer_->release_gpu_waits(5000);
                    (void) peer_released();
                    (void) tp_peer_->peer_released();
                    if (r0 >= 0) err = err_tp;
                    return false;
                }
                if (r0 > 0 && r1 > 0) break;
                basalt::platform::cpu_relax();
            }
        }
        if (served) served();
        if (!commit_early(err)) return false;
        const bool ok0 = run_end(out, err);
        std::string err1;
        const bool ok1 = tp_peer_->run_end(nullptr, err1);
        if (!ok0) return false;
        if (!ok1) { err = err1; return false; }
        return true;
    }
    bool one_card = false;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (v->lb_ > 0 && v->h_flag_ != nullptr) *(volatile uint32_t*) (v->h_flag_ + 12) = 0;
        one_card = one_card || (v->next_ != nullptr && v->next_->device_ == device_);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    auto release_from = [](Verifier* first, Verifier* stop) {
        for (Verifier* s = first; s != stop; s = s->next_) {
            s->release_gpu_waits(5000);
            (void) s->peer_released();
        }
    };
    for (Verifier* v = this; v != nullptr && !one_card; v = v->next_)
        if (!v->run_begin(T, tokens, pos0, err)) {
            release_from(this, v);
            return false;
        }
    void* u = user;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (one_card && !v->run_begin(T, tokens, pos0, err)) return false;
        if (!v->run_serve(pool, u, err)) {
            release_from(v, one_card ? v->next_ : nullptr);
            return false;
        }
        if (v->next_ == nullptr && served) served();
        if (v->next_ == nullptr && !v->commit_early(err)) return false;
        if (!v->run_end(v->next_ == nullptr ? out : nullptr, err)) {
            release_from(v->next_, one_card ? v->next_ : nullptr);
            return false;
        }
        u = v->next_user_;
    }
    return true;
}

// The window's staging and launch, and the flags that need no host service.
bool Verifier::run_begin(int T, const int32_t* tokens, int64_t pos0, std::string& err, cudaEvent_t after) {
    using namespace basalt::kernels;
    if (!commit_flush(err)) return false;
    if (early_) { err = "verify: commit_early committed a window the session never kept"; return false; }
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > solo_max_t()) { err = "verify: window size out of range"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (!refresh_ar(err) || !capture(T, err) || !capture_commit(err)) return false;
    DecodeGaps& gm = decode_gaps();
    gm.mark(11);
    const Clock::time_point t0 = Clock::now();
    decode_events().record(DecodeEvents::kRunEntry, cs_, 1);
    if (!staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool ple_on = ss.ple.ready() && ple_stage();
    static const bool ple_check = basalt::core::exp_flag("ple_dev", 0) == 2;   // both gathers, compared at the end
    const bool do_ple = ple_on && tp_rank_ != 1 && (ple_dev_ == nullptr || ple_check);   // the host's gather
    if (ple_on && ple_dev_ != nullptr) {
        h_pprev_[0] = ss.ple_prev[0];
        h_pprev_[1] = ss.ple_prev[1];
    }
    fl_.ple_rows.resize((size_t) kVerifyMaxT * PLE_N_HEADS);
    uint32_t* const ple_rows = fl_.ple_rows.data();
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        ss.ple.table->prefetch_batch(ple_rows, (size_t) T);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    gm.mark(12);
    const bool tail = tail_on();   // the graph launched below runs the device-planned tail
    gs_split_ = tail && gs_mixl_ != nullptr;
    if (gs_split_ && !gs_live_ && !gs_move(true, err)) return false;
    if (tail && !dm_hoisted_) {   // this window's residency, then the peer window ahead of CUDA0's
        if (!dm_begin(err, &gm)) return false;   // dm_hoisted_: run()'s TP2 prepass already launched the peer serving
    }
    ms_host += ms_since(t0);
    if (prof_on_) decode_gaps().verify_end = 0;   // set again only by a collected window
    const Clock::time_point tl = Clock::now();
    DecodeEvents& dev = decode_events();
    dev.stamp(5);
    if (next_ == nullptr && dev.on) { dev.next_window(); dev.record(DecodeEvents::kVerifyPre, cs_); }
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // an async commit still running: the window's first node waits for it once the commit's begin kernel has run (the
    // device then knows the epoch); if that does not happen within moments, the window follows the commit on the device
    if (!finisher_on() || (commit_pending_ && !commit_begun()))
        order_after_commit(true);
    if (after != nullptr) cudaStreamWaitEvent(cs_, after, 0);   // behind another verifier's work on the same state
    if (wait_ev_ != nullptr) {
        cudaStreamWaitEvent(cs_, wait_ev_, 0);
        wait_ev_ = nullptr;
    }
    *(volatile int32_t*) h_head_from_ = head_sampling_ ? std::clamp(head_from_, 0, T) : T;
    head_from_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (tp_sync_ == nullptr) set_head_keep(head_keep());
    if (!hs_launch(T, err)) {
        if (tail) { release_gpu_waits(5000); (void) peer_released(); }
        return false;
    }
    if (tp_sync_ != nullptr && getenv("BASALT_V83_MAGIC") != nullptr) basalt::model::tp_v85_seed(tp_sync_->head_epoch);
    if (tp_sync_ != nullptr && getenv("BASALT_V87_PID") != nullptr) {
        std::fprintf(stderr, "v87 LAUNCH rank=%d pid=%d T=%d ep=%p sig=%p\n", tp_rank_, (int) getpid(), T,
                     (void*) tp_sync_->head_epoch, (void*) tp_sync_->head_sig);
        std::fflush(stderr);
    }
    {   // v83 DIAG: re-seed the head epoch words once, right before the first window launches,
        // from the same pointer the graphs read. READBACKs (tp_head.cu) show the kernel's view.
        static bool v83_seeded = false;
        if (!v83_seeded && tp_sync_ != nullptr && getenv("BASALT_V83_MAGIC") != nullptr && tp_sync_->head_epoch &&
            tp_sync_->head_sig) {
            v83_seeded = true;
            const uint64_t m = 100ull;
            (void) cudaMemcpy(tp_sync_->head_epoch, &m, sizeof(m), cudaMemcpyHostToDevice);
            (void) cudaMemcpy(tp_sync_->head_sig, &m, sizeof(m), cudaMemcpyHostToDevice);
            uint64_t bs = 0, be = 0;
            (void) cudaMemcpy(&bs, tp_sync_->head_sig, sizeof(bs), cudaMemcpyDeviceToHost);
            (void) cudaMemcpy(&be, tp_sync_->head_epoch, sizeof(be), cudaMemcpyDeviceToHost);
            std::fprintf(stderr, "v83 SEED rank=%d ep=%p sig=%p readback ep=%llu sig=%llu\n", tp_rank_,
                         (void*) tp_sync_->head_epoch, (void*) tp_sync_->head_sig,
                         (unsigned long long) be, (unsigned long long) bs);
            std::fflush(stderr);
        }
    }
    const cudaError_t le = cudaGraphLaunch(ar_off_ ? exec_nr_[T] : exec_[T], cs_);
    if (tp_rank_ == 1) {
        static bool once15 = false;
        if (!once15) {
            once15 = true;
            std::fprintf(stderr, "v15 RANK1 launched: ptr_flag=%p own=%u/%u/%u lb=%d T=%d\n",
                         (void*) h_flag_,
                         h_flag_ != nullptr ? ((volatile uint32_t*) h_flag_)[0] : 0u,
                         h_flag_ != nullptr ? ((volatile uint32_t*) h_flag_)[8] : 0u,
                         h_flag_ != nullptr ? ((volatile uint32_t*) h_flag_)[12] : 0u, lb_, T);
            std::fflush(stderr);
        }
    }
    in_place_run_ = T == 1 ? (ar_off_ ? 1 : 0) : -1;
    if (next_ == nullptr) dev.record(DecodeEvents::kVerifyPost, cs_);
    ms_launch += ms_since(tl);
    if (le != cudaSuccess) {
        if (tail) { release_gpu_waits(5000); (void) peer_released(); }
        err = std::string("verify: launch: ") + cudaGetErrorString(le);
        return false;
    }
    if (tp_rank_ == 0) {
        static bool once14a = false;
        if (!once14a) {
            once14a = true;
            std::fprintf(stderr, "v14 RUNBEGIN launched T=%d lb=%d ar_on=%d\n", T, lb_,
                         ar_on() ? 1 : 0);
            std::fflush(stderr);
        }
    }
    lz_pending_ = false;   // the window applies the lazy layers (lazy_on) before their GDN kernels
    // tensor mode raises the zero-doorbell hand-off right after the graph's launch (before any host-side launch
    // such as early_sample / taps_hook_ / post_launch), so a lazy module load in those hooks cannot deadlock behind a
    // rank spinning on m_flag_
    if (tp_sync_ != nullptr) (void) cudaStreamQuery(cs_);
    // (12-16, t_9850e417 FIX-D) the doorbell pair's k=0 hand-off, raised eagerly after BOTH
    // graphs launched - the pattern the block below documents for the zero-doorbell mode, applied
    // to the doorbell. Stage 1 records its PLE wait on +8 (record_layer.cpp:75, lb_==1; the
    // record_inputs side-stream) and, under dm, m_flag_ >= 2 (:77), while every raise of those
    // words sat behind a device-progress gate (rank 0's gather at serve_poll k=0 behind ring 1,
    // rank 1's behind its dead ring 2, do_ple rank-0-gated) - the pair starved with all-zero
    // TpSync counters in every arm (v2-v9). Safety: stage 0 records no m_flag_ wait in doorbell
    // mode (ar_on()/dm false there), pool waits are >= 2 and stay behind serve_poll's per-layer
    // ring gates, and +8 rises only where its wait was recorded WITH the rows staged (this host
    // gather, or the device-PLE path that records no +8 wait).
    if (tp_sync_ != nullptr && !ar_on() && lb_ == 0) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                if (tp_peer_ != nullptr) tp_peer_->release_gpu_waits(5000);
                (void) peer_released();
                return false;
            }
            ms_host += ms_since(tp);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        if (do_ple || ple_dev_ != nullptr) *(volatile uint32_t*) (h_flag_ + 8) = 1;
        *(volatile uint32_t*) h_flag_ = 1;
        fl_.ple_early = true;
        if (tp_rank_ == 0) {
            static bool once14b = false;
            if (!once14b) {
                once14b = true;
                std::fprintf(stderr,
                    "v16 FIXD: own=%u/%u/%u peer=%u/%u/%u ptr_peer=%p do_ple=%d\n",
                    ((volatile uint32_t*) h_flag_)[0], ((volatile uint32_t*) h_flag_)[8],
                    ((volatile uint32_t*) h_flag_)[12],
                    tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[0] : 0u,
                    tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[8] : 0u,
                    tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[12] : 0u,
                    tp_peer_ != nullptr ? (void*) tp_peer_->h_flag_ : nullptr,
                    do_ple ? 1 : 0);
                std::fflush(stderr);
            }
        }

        if (tp_peer_ != nullptr) {
            if (do_ple)
                std::memcpy(tp_peer_->h_ple_, h_ple_,
                            (size_t) T * (size_t) g.n_embd * sizeof(float));
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
            if (do_ple || ple_dev_ != nullptr) *(volatile uint32_t*) (tp_peer_->h_flag_ + 8) = 1;
            *(volatile uint32_t*) tp_peer_->h_flag_ = 1;
        }
        // (12-16 v16, t_9850e417) the STAGE word: v14's SERVE print showed +12=0 on BOTH
        // ranks while flag/+8 were 1/1. In single-pass the only raiser is record.cpp:52
        // signal_flag(next_) and next_ is null in the TP2 pair (the peer is not in the
        // chain) - so stage k+1's wait spins, the ring never fires, seq stays 0. The rows
        // are staged (do_ple gathered them), so the raise is data-correct; raise it now
        // beside flag/+8 for both ranks. Print AFTER this block so the dump reflects the
        // post-raise state (v14/v15 printed before the peer raise - misreading of that
        // ordering, not a lost write).
        if (do_ple || ple_dev_ != nullptr) {
            *(volatile uint32_t*) (h_flag_ + 12) = 1;
            if (tp_peer_ != nullptr) *(volatile uint32_t*) (tp_peer_->h_flag_ + 12) = 1;
        }
        if (tp_rank_ == 0) {
            static bool once16c = false;
            if (!once16c) {
                once16c = true;
                std::fprintf(stderr,
                    "v16 FIXD post-raise: own=%u/%u/%u peer=%u/%u/%u ptr_peer=%p do_ple=%d\n",
                    ((volatile uint32_t*) h_flag_)[0], ((volatile uint32_t*) h_flag_)[8],
                    ((volatile uint32_t*) h_flag_)[12],
                    tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[0] : 0u,
                    tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[8] : 0u,
                    tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[12] : 0u,
                    tp_peer_ != nullptr ? (void*) tp_peer_->h_flag_ : nullptr,
                    do_ple ? 1 : 0);
                std::fflush(stderr);
            }
        }
    }
    if (tp_sync_ != nullptr && ar_on() && tp_rank_ != 1) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                if (tp_peer_ != nullptr) tp_peer_->release_gpu_waits(5000);
                (void) peer_released();
                return false;
            }
            if (tp_peer_ != nullptr) {
                std::memcpy(tp_peer_->h_ple_, h_ple_, (size_t) T * (size_t) g.n_embd * sizeof(float));
                // (12-16, t_9850e417 FIX-C) the rows are in the peer's host slot now: rank 1 never
                // raises its own +8 (do_ple is rank-0-only), so its graphs' PLE waits used to starve.
                std::atomic_thread_fence(std::memory_order_seq_cst);
                basalt::platform::store_fence();
                *(volatile uint32_t*) (tp_peer_->h_flag_ + 8) = 1;
            }
            ms_host += ms_since(tp);
        }
        ar_handoff();
        if (tp_peer_ != nullptr) tp_peer_->ar_handoff();
    }
    // a sampled or penalized request's head sampling queued behind the window now, not after a sync
    const float phase_t = phase_.active() ? phase_.think_temperature : sampling_.temperature;
    const bool sampled = phase_t > 0.0f && (!sampling_.greedy || phase_.active());
    const bool biased = sampling_.logit_bias != nullptr;
    const bool early_sample = le_ >= g.n_layers && head_sampling_ && (sampled || hist_d_ != nullptr || biased);
    // the draft probe: row t asks for the probability of the window's token t + 1
    const bool probe = draft_probe_ && head_sampling_ && sampled && T > 1 && le_ >= g.n_layers;
    // the sampled rows' kept lists; the wide path keeps none
    top_valid_ = head_sampling_ && sampled && le_ >= g.n_layers &&
                 sampler_list_len(sampling_.top_k, (int) n_vocab_) <= kSamplerNarrowMax;
    if (probe)
        for (int t = 0; t + 1 < T; ++t) h_q_[t] = tokens[t + 1];
    if (early_sample) {
        SamplerParams sp = sampling_;
        if (phase_.active()) { sp.temperature = phase_.think_temperature; sp.greedy = false; }
        sp.counter = (uint64_t) pos0;
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (sampler_list_len(sp.top_k, (int) n_vocab_) > kSamplerNarrowMax && sampled && !exact_head_rows(T, err)) {
            release_gpu_waits(5000);
            (void) peer_released();
            return false;
        }
if (!(tp_sync_ != nullptr && tp_rank_ == 0 && head_keep_d_ != nullptr)) {   // v96: the TP pair's finish already merged both ranks into m_out
        sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, probe ? m_q_ : nullptr,
                            probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
        }
    }
    if (tp_sync_ == nullptr) (void) cudaStreamQuery(cs_);
    if (taps_hook_) {
        const std::function<void()> f = std::move(taps_hook_);
        taps_hook_ = nullptr;
        if (df_taps_event() != nullptr) f();   // (set before refresh_ar chose the graph: this one may record no event)
    }
    if (auto f = take_post_launch()) f();
    gm.mark(15);
    fl_.T = T;
    fl_.pos0 = pos0;
    fl_.k = 0;
    fl_.waiting = false;
    fl_.do_ple = do_ple;
    fl_.sampled = sampled;
    fl_.biased = biased;
    fl_.early_sample = early_sample;
    fl_.probe = probe;
    if (ar_on()) {
        if (tp_sync_ == nullptr) {
            if (do_ple) {
                const Clock::time_point tp = Clock::now();
                if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                    release_gpu_waits(5000);
                    (void) peer_released();
                    return false;
                }
                ms_host += ms_since(tp);
            }
            ar_handoff();
        }
    } else {
    // the side branch of layer 1's PLE projections (and a stage starting at layer 1) waits for the rows alone
    const bool ple_early = (ple_side_[ar_off_ ? 1 : 0] || lb_ == 1) && do_ple;
    if (ple_early) {
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
            release_gpu_waits(5000);
            (void) peer_released();
            return false;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        *(volatile uint32_t*) (h_flag_ + 8) = 1;
        ms_host += ms_since(tp);
    }
    fl_.ple_early = ple_early;
    }
    return true;
}

// A2.5 — publish this layer's entry kinds where the pool reads them: this rank's sink, and under TP2 the
// export target too (the shared dispatch reads rank-0's sink — under the tier the kinds must be the
// CALLING rank's, or rank 1's pool would serve rank 0's cold set).  Null clears both; the tier flag rides
// along (window-invariant).  The TP2 dual serve loop calls the ranks' serve_poll one after the other on a
// single host thread, so the two publishes cannot interleave.
void Verifier::set_ext_kind(const int32_t* kind) {
    sink_.ext_kind = kind;
    sink_.ext_ingraph_tier = ep_tier_ingraph_;
    if (ext_kind_target_ != nullptr) {
        ext_kind_target_->ext_kind = kind;
        ext_kind_target_->ext_ingraph_tier = ep_tier_ingraph_;
    }
}

// The host's side of the window: each layer's ring, served as the GPU reaches it.
bool Verifier::run_serve(PoolMultiFn pool, void* user, std::string& err) {
    for (;;) {
        const int r = serve_poll(pool, user, err);
        if (r != 0) return r > 0;
        basalt::platform::cpu_relax();
    }
}

int Verifier::serve_poll(PoolMultiFn pool, void* user, std::string& err) {
    using namespace basalt::kernels;
    if (ar_on()) return 1;   // the graph plans every layer on the device
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_.T;
    const bool do_ple = fl_.do_ple, ple_early = fl_.ple_early;
    const uint32_t* const ple_rows = fl_.ple_rows.data();
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    while (fl_.k < steps) {
        const int64_t k = fl_.k;
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        if (!fl_.waiting) {
            fl_.waiting = true;
            fl_.wait_t0 = fl_.last_flush = Clock::now();
            fl_.spins = 0;
            progress_at("verify window: waiting for the GPU to reach layer", l);
            if (tp_rank_ == 0) {
                static bool once14c = false;
                if (!once14c) {
                    once14c = true;
                    std::fprintf(stderr,
                        "v14 SERVE k=%lld want=%u seq=%u own=%u/%u/%u peer=%u/%u/%u\n",
                        (long long) k, want, *seq,
                        ((volatile uint32_t*) h_flag_)[0], ((volatile uint32_t*) h_flag_)[8],
                        ((volatile uint32_t*) h_flag_)[12],
                        tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[0] : 0u,
                        tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[8] : 0u,
                        tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[12] : 0u);
                    std::fflush(stderr);
                }
            }
        }
        if (*seq < want) {
            if ((++fl_.spins & 1023u) != 0) {
                if (tp_rank_ == 0 && (fl_.spins == 64 || (fl_.spins % 10000u == 0 && (fl_.spins & 8191u) != 0))) {
                    static double t17last = -1e9;
                    const double t17now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    if (t17now - t17last > 1.0) {
                        t17last = t17now;
                        const cudaError_t q0 = cudaStreamQuery(cs_);
                        std::fprintf(stderr,
                            "v17 SPIN k=%lld want=%u seq=%u streamQ=%d ownA=%u ownB=%u "
                            "ownF=%u/%u/%u peerA=%u peerB=%u peerF=%u/%u/%u\n",
                            (long long) k, want, *seq, (int) q0,
                            ((volatile uint32_t*) h_flagA_)[0], ((volatile uint32_t*) h_flagB_)[0],
                            ((volatile uint32_t*) h_flag_)[0], ((volatile uint32_t*) h_flag_)[8],
                            ((volatile uint32_t*) h_flag_)[12],
                            tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flagA_)[0] : 0u,
                            tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flagB_)[0] : 0u,
                            tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[0] : 0u,
                            tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[8] : 0u,
                            tp_peer_ != nullptr ? ((volatile uint32_t*) tp_peer_->h_flag_)[12] : 0u);
                        std::fflush(stderr);
                    }
                }
                return 0;
            }
            const auto now = Clock::now();
            if (now - fl_.last_flush > std::chrono::microseconds(2000)) {
                fl_.last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    const bool drained = release_gpu_waits(5000);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")" +
                          released_note(drained) + peer_released();
                    return -1;
                }
            }
            if (now - fl_.wait_t0 > std::chrono::seconds(20)) {
                // the caller ends the engine; no spin kernel may outlive it
                const std::string words = dm_note();   // read before the release overwrites them
                // DIAGNOSTICS ONLY (t_e18c359b): the pair's epoch words, read pre-release too.
                const std::string ep_note = tp_pair_note();
                const bool drained = release_gpu_waits(5000);
                err = "verify: timed out at layer " + std::to_string(l) + words + ep_note + released_note(drained) + peer_released();
                return -1;
            }
            return 0;
        }
        basalt::platform::load_fence();   // the ring was seen: what it covers is read after it
        fl_.waiting = false;
        const Clock::time_point a = fl_.wait_t0;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot();
        const int n = T;
        progress_at("verify window: the CPU experts of layer", l);
        if (tail_on()) {   // the ring's own rows and tiers: the pool computes the CPU's entries only
            const basalt::kernels::DmRing& R = dm_->h_ring[k];
            set_ext_kind(R.kind);   // A2.5: this rank's kinds where the pool reads them (TP2: rank-0's sink too)
            if (pool != nullptr)
                pool(user, dm_->h_x + (size_t) k * dm_->x_stride, R.ids, n, ss.k, h_ymiss_, l);
            set_ext_kind(nullptr);
        } else if (pool != nullptr)
            pool(user, h_x_, h_ids_, n, ss.k,
                 h_ymiss_, l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple && !ple_early) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return -1;
            }
            // (12-16, t_9850e417 FIX-C) doorbell TP2: this single gather feeds BOTH ranks - the
            // peer's PLE rows go to its host slot and its +8 ('rows ready') rises after the same
            // store fence that guards *flag = want, so the ordering the PLE wait (record_inputs/
            // record_layer) needs holds on the peer exactly as it does here.
            if (tp_peer_ != nullptr)
                std::memcpy(tp_peer_->h_ple_, h_ple_,
                            (size_t) T * (size_t) g.n_embd * sizeof(float));
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
            if (tp_peer_ != nullptr) *(volatile uint32_t*) (tp_peer_->h_flag_ + 8) = 1;
            ms_host += ms_since(tp);
        }
        *flag = want;
        if (tail_on() && dm_->warm != nullptr && l + 1 < le_) {   // the next layer's warm-up
            CpuWarm& w = *dm_->warm;
            warm_pool_->idle_stop();
            w.layer = (int) (l + 1);
            w.n_tok = std::min(n, (int) kVerifyMaxT);
            w.xq = dm_->h_xq + (size_t) k * dm_->xq_stride;
            w.res0 = dm_->shadow0.data() + (size_t) (l + 1) * g.n_expert;
            w.res1 = dm_->pdev >= 0 ? dm_->shadow1.data() + (size_t) (l + 1) * g.n_expert : nullptr;
            w.arrive.store(0, std::memory_order_relaxed);
            w.ready.store(0, std::memory_order_relaxed);
            w.blob = nullptr;
            warm_pool_->idle_start(&warm_job, &w, 2 * warm_pool_->active_workers());
        }
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
        ++fl_.k;
    }
    if (tail_on() && dm_->warm != nullptr) warm_pool_->idle_stop();
    return 1;
}

// The window's results are garbage when one of its bounded device waits timed out (wait_abort.hpp).
bool Verifier::window_intact(std::string& err) {
    const unsigned long long code = basalt::kernels::wait_abort_code();
    if (code == 0) return true;
    err = "verify: a device wait timed out (" + basalt::kernels::wait_abort_text(code) + "); the window is discarded; restart the engine";
    return false;
}

// The zero-doorbell graph plans every layer on the device and never rings h_seq_: the host raises the hand-off once,
// after the window's PLE rows are in h_ple_, and then only waits for the window's end.
void Verifier::ar_handoff() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    *(volatile uint32_t*) h_flag_ = 1;
    *(volatile uint32_t*) (h_flag_ + 8) = 1;
}

bool Verifier::ar_plan_intact(std::string& err) {
    // --force-zero-doorbell arms this graph over a cold table: the refusal stays armed even under the
    // force, so a forced window that plans a tier expert 500s with the first-bad-entry words below -
    // it must never silently decode against VRAM slots that hold some other expert.
    if (!ar_on() || h_plan_err_ == nullptr || *(volatile uint32_t*) h_plan_err_ == 0) return true;
    *(volatile uint32_t*) h_plan_err_ = 0;   // the table changed under the window
    err = std::string("verify: the zero-doorbell plan met an expert that is not in VRAM (") +
          (ar_forced_ ? "--force-zero-doorbell arms this graph over a cold table"
                      : "the residency table changed during the window") + ")";
    // diagnostics: which entry the plan rejected, and whether the host mirror and the device table agree
    const uint32_t* e = (const uint32_t*) h_plan_err_;
    {
        char buf[256];
        int len = snprintf(buf, sizeof(buf), " [first bad entry j=%u eid=%u res=%u n=%u n_expert=%u", (unsigned) e[1],
                           (unsigned) e[2], (unsigned) e[3], (unsigned) e[4], (unsigned) e[5]);
        const int64_t ne = g_ != nullptr ? g_->n_expert : 0;
        if (hits_.h_res != nullptr && ne > 0) {
            int32_t lo = 0x7fffffff;
            int64_t neg = 0, tot = 0;
            const int64_t lb = lb_, le = le_ < 0 ? g_->n_layers : le_;
            for (int64_t l = lb; l < le; ++l)
                for (int64_t x = 0; x < ne; ++x) {
                    const int32_t v = hits_.h_res[l * ne + x];
                    if (v < 0) ++neg;
                    ++tot;
                    lo = std::min(lo, v);
                }
            len += snprintf(buf + len, sizeof(buf) - (size_t) len, "; host table [%lld,%lld): min=%d neg=%lld/%lld",
                            (long long) lb, (long long) le, lo, (long long) neg, (long long) tot);
        }
        if (hits_.d_res != nullptr && ne > 0) {   // the device table the plan read, layer by layer
            const int64_t lb = lb_, le = le_ < 0 ? g_->n_layers : le_;
            std::vector<int32_t> back((size_t) (le - lb) * (size_t) ne);
            if (cudaMemcpy(back.data(), hits_.d_res + lb * ne, (size_t) back.size() * 4, cudaMemcpyDeviceToHost) ==
                cudaSuccess) {
                int64_t neg = 0, mismatch = 0;
                long long first_mm = -1;
                for (size_t i = 0; i < back.size(); ++i) {
                    if (back[i] < 0) ++neg;
                    if (hits_.h_res != nullptr && hits_.h_res[lb * ne + (int64_t) i] != back[i]) {
                        ++mismatch;
                        if (first_mm < 0) first_mm = (long long) i;
                    }
                }
                len += snprintf(buf + len, sizeof(buf) - (size_t) len,
                                "; device table: neg=%lld/%zu mismatch-vs-host=%lld (first at +%lld)", (long long) neg,
                                back.size(), (long long) mismatch, first_mm);
            }
        }
        len += snprintf(buf + len, sizeof(buf) - (size_t) len, "]");
        err += buf;
    }
    return false;
}

// The window's end: the GPU's finish, the profile, and on the last stage the head's picks.
bool Verifier::run_end(int32_t* out, std::string& err) {
    using namespace basalt::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    DecodeGaps& gm = decode_gaps();
    const int T = fl_.T;
    const int64_t pos0 = fl_.pos0;
    const bool sampled = fl_.sampled, biased = fl_.biased, early_sample = fl_.early_sample, probe = fl_.probe;
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall watchdog
    // then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no spin kernel
    // outlives the process - which could leave the GPU in a lost state.  The wait itself stays a blocking sync: polling
    // with cudaStreamQuery here would cost decode time (a core calling the driver beside the expert workers).
    const cudaError_t se = cudaStreamSynchronize(cs_);
    gm.mark(-1);
    const bool dm_ok = dm_end(err);
    if (!window_intact(err) || !dm_ok) return false;
    if (tp_sync_ != nullptr && basalt::model::tp_sync_timed_out(*tp_sync_)) {
        err = "tensor mode: an all-reduce between the cards timed out in this window; the link resets before the next one";
        return false;
    }
    if (hs_two_ && head_screened_ && basalt::kernels::q80p_vhead_link_failed(hs_link_)) {
        err = "verify: the peer's share of the head did not answer; the window is discarded; restart the engine";
        return false;
    }
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    if (!basalt::core::cuda_drain_error("the verify window's end")) {
        err = "verify: an error latched at the window's end";
        return false;
    }
    if (!ar_plan_intact(err)) return false;
    if (fl_.do_ple && ple_dev_ != nullptr) {   // --exp ple_dev=2: the device's rows against the host's
        const size_t nf = (size_t) T * (size_t) g.n_embd;
        std::vector<float> dv(nf);
        basalt::core::device_copy(dv.data(), ple_, nf * 4, cudaMemcpyDeviceToHost);
        size_t bad = 0, first = nf;
        for (size_t i = 0; i < nf; ++i)
            if (std::memcmp(&dv[i], &h_ple_[i], 4) != 0) { ++bad; if (first == nf) first = i; }
        if (bad > 0)
            basalt::log::warn("basalt ple", "check: T %d pos %lld prev %d %d tok0 %d: %zu of %zu differ, first %zu (%g vs %g)", T,
                              (long long) pos0, h_pprev_[0], h_pprev_[1], h_tok_[0], bad, nf, first, dv[first], h_ple_[first]);
    }
    constexpr int64_t wstat_every = 200;   // windows per report
    if (tail_on() && dm_->wstat != nullptr && (dm_->wstat_t += T, ++dm_->wstat_windows == wstat_every)) {
        // --wait-stats: the last wstat_every windows' counters
        std::vector<unsigned long long> w((size_t) kDmStatWords);
        basalt::core::device_copy(w.data(), dm_->wstat, w.size() * 8, cudaMemcpyDeviceToHost);
        cudaMemset(dm_->wstat, 0, w.size() * 8);
        const double nw = (double) dm_->wstat_windows;
        basalt::log::raw("basalt verify: dm_wait over %lld windows (avg T %.2f):\n%s", (long long) dm_->wstat_windows,
                     dm_->wstat_t / nw, basalt::kernels::dec_moe_stats_text(w.data(), nw).c_str());
        dm_->wstat_windows = 0;
        dm_->wstat_t = 0;
    }
    // the window does not retire the commit: whoever reads the session from the host or another stream calls wait_commit(),
    // and a finished event is noticed here at no cost
    if (commit_pending_ && cudaEventQuery(commit_done_) == cudaSuccess) commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    gm.mark(0);
    if (prof_on_) collect_profile();   // the window's GPU stage stamps
    gm.mark(1);
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the position it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers || tp_rank_ == 1) {   // earlier stage or TP=2 rank 1: no host sampling or pick readback
        ++windows;
        return true;
    }
    if (head_sampling_ && (sampled || hist_d_ != nullptr || biased) && !early_sample) {
        SamplerParams sp = sampling_;
        if (phase_.active()) sp.temperature = phase_.think_temperature;
        sp.counter = (uint64_t) pos0;
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (sampler_list_len(sp.top_k, (int) n_vocab_) > kSamplerNarrowMax && sampled && !exact_head_rows(T, err))
            return false;
if (!(tp_sync_ != nullptr && tp_rank_ == 0 && head_keep_d_ != nullptr)) {   // v96: the TP pair's finish already merged both ranks into m_out
        sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, probe ? m_q_ : nullptr,
                            probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    gm.mark(2);
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    for (int t = 0; t < T && t < 2; ++t) {
        char tg[160];
        unsigned long long t_ep = 0, t_sig = 0;
        unsigned t_ab = 0, t_to = 0, t_arr = 0, t_ra0 = 0, t_ra1 = 0;
        long long t_mo0 = -1, t_mo1 = -1;
        const void *t_epp = nullptr, *t_sigp = nullptr;
        if (tp_sync_ != nullptr) {
            t_epp = (const void*) tp_sync_->head_epoch;
            t_sigp = (const void*) tp_sync_->head_sig;
            if (tp_sync_->head_epoch)
                (void) cudaMemcpy(&t_ep, tp_sync_->head_epoch, sizeof(t_ep), cudaMemcpyDeviceToHost);
            if (tp_sync_->head_sig)
                (void) cudaMemcpy(&t_sig, tp_sync_->head_sig, sizeof(t_sig), cudaMemcpyDeviceToHost);
            if (tp_sync_->head_arrive)
                (void) cudaMemcpy(&t_arr, tp_sync_->head_arrive, sizeof(t_arr), cudaMemcpyDeviceToHost);
            if (tp_sync_->head_row_arr) {
                (void) cudaMemcpy(&t_ra0, tp_sync_->head_row_arr, sizeof(t_ra0), cudaMemcpyDeviceToHost);
                (void) cudaMemcpy(&t_ra1, tp_sync_->head_row_arr + 1, sizeof(t_ra1), cudaMemcpyDeviceToHost);
            }
            t_ab = tp_sync_->h_abort ? *tp_sync_->h_abort : 0u;
            t_to = tp_sync_->h_timeout ? *tp_sync_->h_timeout : 0u;
        }
        if (m_out_ != nullptr) {
            (void) cudaMemcpy(&t_mo0, m_out_, sizeof(int32_t), cudaMemcpyDeviceToHost);
            (void) cudaMemcpy(&t_mo1, m_out_ + 1, sizeof(int32_t), cudaMemcpyDeviceToHost);
        }
        std::snprintf(tg, sizeof(tg),
                      "window pos=%lld T=%d lb=%d t=%d ep=%llu sig=%llu ab=%u to=%u arr=%u ra=%u,%u mo=%lld,%lld epp=%llx sigp=%llx",
                      (long long) fl_.pos0, T, (int) lb_, t, t_ep, t_sig, t_ab, t_to, t_arr, t_ra0, t_ra1,
                      t_mo0, t_mo1, (unsigned long long) (uintptr_t) t_epp, (unsigned long long) (uintptr_t) t_sigp);
        v73_dump(tg, head_logits_ + (size_t) t * (size_t) n_vocab_, (int) n_vocab_, out[t]);
    }
    if (phase_.enabled) phase_.observe(reinterpret_cast<const int32_t*>(out), T);
    gm.mark(3);
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

void Verifier::set_plan_slot() {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.ext_kind = nullptr;   // the host-planned sink carries no device kind table
    sink_.staging_cap = kStagingHost;
}

// Flag B only rises.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    std::atomic_ref<uint32_t> f(*flag);
    uint32_t cur = f.load();
    while (cur < value && !f.compare_exchange_strong(cur, value)) {}
}

// The PCIe groups are planned: raise flag B for the layer (the graph waits for it before staging them).
void Verifier::raise_flag_b(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    raise_flag(v->h_flagB_, v->cur_layer_ + 1);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    basalt::platform::store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

}  // namespace basalt::core
