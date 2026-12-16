#include "common.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/model/tp_link.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

namespace basalt::core {
using namespace verify_detail;

struct TpPeek {
    cudaStream_t st = nullptr;
    cudaEvent_t ev = nullptr;
    uint64_t* hbuf = nullptr;
    bool ready = false;
};
static TpPeek g_tp_peek;   // (12-16) the stall-path peek's pre-built resources

namespace verify_detail {
std::atomic<Verifier*> g_live[kLiveMax];
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void tp_peek_prime() {
    if (g_tp_peek.ready) return;
    if (cudaHostAlloc((void**) &g_tp_peek.hbuf, sizeof(uint64_t),
                      cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
        cudaStreamCreateWithFlags(&g_tp_peek.st, cudaStreamNonBlocking) == cudaSuccess &&
        cudaEventCreateWithFlags(&g_tp_peek.ev, cudaEventDisableTiming) == cudaSuccess)
        g_tp_peek.ready = true;
    (void) cudaGetLastError();
}
void diag_active_verifier(std::FILE* f) {
    int live = 0;
    for (auto& slot : g_live) live += slot.load() != nullptr ? 1 : 0;
    if (live > 1) {   // a layer split's stages (and a pipelined pair's chains): each one's window
        for (auto& slot : g_live)
            if (const Verifier* v = slot.load()) v->diag(f);
        Verifier::tp_pair_note_diag(f);   // DIAGNOSTICS ONLY (t_e18c359b): the TP pair lives on THIS branch —
                                          // site-2 v4 sat after this return and could never print for a pair
        return;
    }
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
    // DIAGNOSTICS ONLY (t_e18c359b, site 2): the serve_poll 20 s timeout branch that carries site 1 is
    // unreachable under the --stall-seconds watchdog (it kills the engine before any rank waits 20 s -
    // proven 12-15 in both stall8 and stall30 boots: zero 'timed out at layer' lines this era).  This
    // function is the diag_verify_fn the stall watchdog calls every report, so the SAME readout rides the
    // path that demonstrably fires.  Print-only through a static member (private access); no state, no
    // sync, tp_link untouched.
    Verifier::tp_pair_note_diag(f);   // DIAGNOSTICS ONLY (t_e18c359b): a member (private access) prints all
}
// every live verifier (a layer split has one per stage), for the release before the engine ends
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "basalt: released the verify window's GPU waits: the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished"
                   : "; its GPU waits were released but the GPU did not finish within 5 s";
}
}

bool Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here reaches
    // them with no API call; UINT32_MAX is past every ring.  (The skip words are device memory, but wait_flag_ge_or
    // also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_})
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    if (h_flag_ != nullptr) {
        *(volatile uint32_t*) (h_flag_ + 8) = UINT32_MAX;
        *(volatile uint32_t*) (h_flag_ + 12) = UINT32_MAX;   // the hand-off a later stage's graph waits for
    }
    basalt::kernels::wait_abort_release();   // the bounded device waits (mid chain, commit finisher) fall through
    if (tp_sync_ != nullptr) basalt::model::tp_sync_abort(*tp_sync_);
    if (dm_ != nullptr) {   // the peer window stops at its next ring; CUDA0's waits on it pass
        *(volatile uint32_t*) (dm_->h_w + 0) = UINT32_MAX;
        *(volatile uint32_t*) (dm_->h_w + 16) = UINT32_MAX;
        *(volatile uint32_t*) (dm_->h_w + 48) = UINT32_MAX;   // the mixer's doorbell and done word
        *(volatile uint32_t*) (dm_->h_w + 52) = UINT32_MAX;
        *(volatile uint32_t*) (dm_->h_w + 60) = UINT32_MAX;   // the release word the combine polls with further peers
        for (DecMoe::XPeer& x : dm_->xp) {
            *(volatile uint32_t*) (x.h_w + 0) = UINT32_MAX;
            *(volatile uint32_t*) (x.h_w + 16) = UINT32_MAX;
        }
        dm_->tag_dirty = true;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_}) {
        if (s == nullptr) continue;
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
            if (ms_since(t0) > timeout_ms) {
                gpu_left_running().store(true);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return true;
}

std::string Verifier::dm_note() const {
    const DecMoe* d = dm_;
    if (d == nullptr) return "";
    auto rd = [](const uint32_t* p) { return *(const volatile uint32_t*) p; };
    const uint32_t seq = rd(h_seq_);
    std::string s = "; device plan: ring " + std::to_string(seq) + " published";
    if (seq >= 1 && (int64_t) seq <= d->rings) {
        const basalt::kernels::DmRing& r = d->h_ring[seq - 1];
        s += " (entries: VRAM " + std::to_string(r.n_vram) + ", peer " + std::to_string(r.n_peer) + ", CPU " +
             std::to_string(r.n_cpu) + ")";
    }
    s += ", host flag " + std::to_string(rd(h_flag_));
    if (d->pdev >= 0) {
        const uint32_t w = rd(d->h_w + 0), done = rd(d->h_w + 16);
        std::string st = "not launched";
        if (d->peer_live) {
            const OnDevice on(d->pdev);
            const cudaError_t q = cudaStreamQuery(d->ps);
            st = q == cudaErrorNotReady ? "running" : q == cudaSuccess ? "finished" : cudaGetErrorString(q);
        }
        s += "; peer card: rung for ring " + std::to_string(w & 0xffffu) + ((w >> 28) & 1u ? " (with entries)" : "") +
             ", finished ring " + std::to_string(done) + ", its kernel " + st;
        const std::string ab = basalt::kernels::dec_moe_peer_diag(d->h_w + 32);
        if (!ab.empty()) s += "; the peer window " + ab;
    }
    for (size_t q = 0; q < d->xp.size(); ++q) {
        const DecMoe::XPeer& x = d->xp[q];
        const uint32_t w = rd(x.h_w + 0), done = rd(x.h_w + 16);
        s += "; peer " + std::to_string(q + 2) + ": rung for ring " + std::to_string(w & 0xffffu) +
             ((w >> 28) & 1u ? " (with entries)" : "") + ", finished ring " + std::to_string(done);
        const std::string ab = basalt::kernels::dec_moe_peer_diag(x.h_w + 32);
        if (!ab.empty()) s += ", its window " + ab;
    }
    return s;
}

// DIAGNOSTICS ONLY (kanban t_e18c359b, 12-15): a pure readout of the TP pair's own counters at a verify
// timeout.  NOT a fix and NOT a sync change: nothing here writes a TpSync word, a kernel, a slot or a flag;
// it observes exactly what tp_allreduce_* leave behind (tp_link.cu untouched).
namespace {
// t_e18c359b (12-16): the peek's stream, event and pinned word are built ONCE by tp_peek_prime() at
// Verifier::init.  The hang path must never allocate, register, or destroy: both 12-16 arms' stall reports
// died exactly where the readout line should print - the throwaway cudaHostAlloc (global driver memory
// lock) and the implicit-sync cudaStreamDestroy/cudaFreeHost deadlock under a pair wedge, which killed the
// report mid-way, skipped end_engine, and left the wedged pair spinning until the harness killed it.
// One 8-byte sync word of the pair, host-side: a direct volatile read when the word sits in the mapped
// host region (the Host link's signals), else a D2H copy on the PRIME-BUILT NON-BLOCKING stream - the copy
// engine is independent of a compute grid still spinning in spin_wait_sys, so the readout lands while an
// all-reduce is parked.  Bounded: no word may stall the timeout path for more than ~750 ms; no allocation
// and no destroy, ever - a timed-out copy stays pending on the stream and the next word reports "?".
bool tp_word_peek(const basalt::model::TpSync& s, const uint64_t* word, uint64_t& out) {
    if (word == nullptr) return false;
    cudaPointerAttributes at{};
    if (cudaPointerGetAttributes(&at, word) == cudaSuccess && at.type == cudaMemoryTypeHost) {
        out = *(const volatile uint64_t*) word;   // the mapped region itself: the Host link's sig words
        return true;
    }
    (void) cudaGetLastError();
    if (!basalt::core::g_tp_peek.ready) return false;   // never allocate here: a "?" is a valid answer
    const OnDevice on(s.dev);
    if (cudaMemcpyAsync(basalt::core::g_tp_peek.hbuf, word, sizeof(uint64_t), cudaMemcpyDeviceToHost,
                        basalt::core::g_tp_peek.st) != cudaSuccess ||
        cudaEventRecord(basalt::core::g_tp_peek.ev, basalt::core::g_tp_peek.st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    while (cudaEventQuery(basalt::core::g_tp_peek.ev) == cudaErrorNotReady) {
        if (ms_since(t0) > 750.0) { (void) cudaGetLastError(); return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool ok = cudaEventQuery(basalt::core::g_tp_peek.ev) == cudaSuccess;
    if (ok) out = *basalt::core::g_tp_peek.hbuf;
    (void) cudaGetLastError();
    return ok;
}
std::string tp_w64(const char* name, const basalt::model::TpSync& s, const uint64_t* word) {
    uint64_t v = 0;
    return std::string(name) + "=" + (tp_word_peek(s, word, v) ? std::to_string(v) : "?");
}
}  // namespace

std::string Verifier::tp_pair_note() const {
    using basalt::model::TpSync;
    const TpSync* own = tp_sync_;
    if (own == nullptr) return "";
    // Both ranks' verifiers register in g_live (what diag_active_verifier walks).  A member reads any
    // instance's privates, so the readout works whichever rank timed out (rank 1 carries no tp_peer_).
    const Verifier* vr[2] = {this, tp_peer_};
    if (vr[1] == nullptr || vr[1]->tp_sync_ == nullptr || vr[1]->tp_sync_ == own)
        for (std::atomic<Verifier*>& slot : g_live) {
            const Verifier* v = slot.load();
            if (v != nullptr && v != this && v->tp_sync_ != nullptr && v->tp_sync_ != own &&
                vr[1] == nullptr)
                vr[1] = v;
        }
    std::string s = "; tp pair at timeout: link ";
    s += basalt::model::tp_link_name(own->link);
    for (int pass = 0; pass < 2; ++pass) {
        bool printed = false;
        for (const Verifier* v : vr) {
            if (v == nullptr || v->tp_sync_ == nullptr || v->tp_sync_->rank != pass) continue;
            const TpSync& t = *v->tp_sync_;
            s += " | rank" + std::to_string(t.rank) + (v == this ? "*" : "") + " dev" + std::to_string(t.dev) +
                 " " + tp_w64("ep", t, t.my_epoch) + " " + tp_w64("sig", t, t.my_sig) + " " +
                 tp_w64("head_ep", t, t.head_epoch) + " " + tp_w64("head_sig", t, t.head_sig);
            s += v->h_seq_ != nullptr
                     ? " ring=" + std::to_string((unsigned) *(const volatile uint32_t*) v->h_seq_)
                     : " ring=?";
            printed = true;
        }
        if (!printed) s += " | rank" + std::to_string(pass) + " absent";
    }
    if (own->h_abort != nullptr && own->h_timeout != nullptr)
        s += " | pair abort=" + std::to_string((unsigned) *(const volatile uint32_t*) own->h_abort) +
             " timeout=" + std::to_string((unsigned) *(const volatile uint32_t*) own->h_timeout);
    return s;
}

// DIAGNOSTICS ONLY (t_e18c359b, site 2): a member walks g_live so the private TpSync/diag state stays
// private; returns the FIRST live pair's tp_pair_note() (a TP2 pair shares one pair), empty without one.
std::string Verifier::tp_pair_note_any() {
    for (std::atomic<Verifier*>& slot : g_live) {
        const Verifier* v = slot.load();
        if (v != nullptr && v->tp_sync_ != nullptr) return v->tp_pair_note();
    }
    return std::string();
}

// DIAGNOSTICS ONLY (t_e18c359b): self-reporting variant — counts of live verifiers and how many carry a
// TpSync, then the pair note if any.  A static MEMBER: tp_sync_ and diag() are private.
void Verifier::tp_pair_note_diag(std::FILE* f) {
    int live = 0, sync = 0;
    const Verifier* any = nullptr;
    for (std::atomic<Verifier*>& slot : g_live) {
        const Verifier* v = slot.load();
        if (v == nullptr) continue;
        ++live;
        if (v->tp_sync_ != nullptr) { ++sync; if (any == nullptr) any = v; }
    }
    const Verifier* gd = g_diag_verifier.load();
    // (12-16) counts print BEFORE the peeking, flushed: the old single fprintf came only after
    // tp_pair_note(), so a stuck peek silently erased the whole line
    std::fprintf(f, "  tp pair at stall: live=%d sync=%d gdiag=%d", live, sync,
                 gd == nullptr ? -1 : (gd->tp_sync_ != nullptr ? 1 : 0));
    std::fflush(f);
    const std::string note = any != nullptr ? any->tp_pair_note() : std::string();
    std::fprintf(f, " note=%d%s\n", (int) note.size(), note.empty() ? "" : (" | " + note.substr(1)).c_str());
    std::fflush(f);
}

// After release_gpu_waits: whether the peer window ended once its doorbell was raised (it waited for CUDA0) or
// still runs (it is stuck inside a ring).
std::string Verifier::peer_released() {
    DecMoe* d = dm_;
    if (d == nullptr || d->pdev < 0 || !d->peer_live) return "";
    const OnDevice on(d->pdev);
    const Clock::time_point t0 = Clock::now();
    cudaError_t q;
    while ((q = cudaStreamQuery(d->ps)) == cudaErrorNotReady && ms_since(t0) < 2000)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (q == cudaErrorNotReady) return "; the peer kernel still runs after the release";
    d->peer_live = false;
    for (DecMoe::XPeer& x : d->xp) {
        if (!x.live) continue;
        const OnDevice onx(x.dev);
        const Clock::time_point tx = Clock::now();
        cudaError_t qx;
        while ((qx = cudaStreamQuery(x.ps)) == cudaErrorNotReady && ms_since(tx) < 2000)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (qx == cudaErrorNotReady) return "; a further peer's kernel still runs after the release";
        x.live = false;
    }
    return q == cudaSuccess ? "; the peer kernel finished once released" : std::string("; the peer kernel: ") + cudaGetErrorString(q);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // outside a verify stage these are the last window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s (layers %lld-%lld, device %d): %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u, hand-off %u\n", current ? "" : " (last window, not the current stage)",
                 (long long) lb_, (long long) (le_ - 1), device_, last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_),
                 rd(h_flagA_), rd(h_flagB_), rd(h_flag_ + 12));
    if (tail_on()) std::fprintf(f, "  %s\n", dm_note().c_str() + 2);
}

}  // namespace basalt::core
