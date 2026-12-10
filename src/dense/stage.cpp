// src/dense/stage.cpp - a second card that holds a dense model's last layers and reads them for the main card.  As the
// prompt split it reads a long prompt's chunks through its layers while the main card reads the next chunk's first layers.
//
// Chunk i: the main card reads layers [0, l0) and hands the BF16 residual to the second card through page-locked memory;
// the second card reads layers [l0, n) of chunk i while the main card reads layers [0, l0) of chunk i + 1, and sends its
// attention layers' cells of the chunk back as it goes.  The main card keeps the last chunks: once the second card's
// recurrent state is back it reads them whole, so the session ends as after a read on the main card alone and decoding is
// untouched.  The stage reads layers [lo, n), its cut set at start from the cards' shares (model/multi_gpu.hpp stage_cuts), and
// the main card keeps the last chunk.  The second card runs the main card's kernels on the same inputs (its int8 attention planned as the main
// card's), so its cells and state are the main card's to the bit.  The block drafter's features are made on the main card
// only (a product's rounding may follow the card's SM count): for the chunks whose rows its context ring keeps, the
// second card sends back the rows of its target layers and the main card projects them and makes their cells after the
// last chunk, in order.
// Without GPU-to-GPU access every copy goes card -> page-locked RAM -> card, each on a copy stream beside the reads.
#include "stage_internal.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/staged_copy.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::dense {

void StageDeleter::operator()(Stage* p) const { delete p; }

Stage::~Stage() {
    {
        const core::OnDevice on(dev);
        cudaDeviceSynchronize();
        for (cudaEvent_t* set : {lin_ready, lin_free, l_done, kv_ready})
            for (int k = 0; k < kSlots; ++k) if (set[k]) cudaEventDestroy(set[k]);
        for (cudaEvent_t e : {state_ready, taps_ready}) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : stage_ev) if (e) cudaEventDestroy(e);
        for (cudaStream_t s : {st.stream, l_in, l_out}) if (s) cudaStreamDestroy(s);
        model.reset();
        arena.reserve(0);
    }
    {
        const core::OnDevice on(main_dev);
        for (cudaStream_t s : {m_out, m_back}) if (s) { cudaStreamSynchronize(s); cudaStreamDestroy(s); }
        for (cudaEvent_t* set : {m_done, handed, kv_free})
            for (int k = 0; k < kSlots; ++k) if (set[k]) cudaEventDestroy(set[k]);
        if (back) cudaEventDestroy(back);
        if (main_mem) cudaFree(main_mem);
    }
    for (uint8_t* p : hand) if (p) cudaFreeHost(p);
    for (uint8_t* p : kv) if (p) cudaFreeHost(p);
    for (uint8_t* p : tap_rows) if (p) cudaFreeHost(p);
    if (state) cudaFreeHost(state);
    if (pos3) cudaFreeHost(pos3);
    if (hand_mem) cudaFreeHost(hand_mem);
}

void Stage::send(Model& m, SessionState& st, int k, bool again, float* tail) {
    const size_t bytes = (size_t) kChunk * m.g.n_embd * 2;
    const cudaStream_t ms = st.stream;
    if (again) cudaStreamWaitEvent(ms, handed[k], 0);
    cudaMemcpyAsync(mout[k], m.cs.x, bytes, cudaMemcpyDeviceToDevice, ms);
    if (tail) cudaMemcpyAsync(tail, m.cs.dacc, bytes * 2, cudaMemcpyDeviceToDevice, ms);
    cudaEventRecord(m_done[k], ms);
    cudaStreamWaitEvent(m_out, m_done[k], 0);
    if (again) cudaStreamWaitEvent(m_out, lin_ready[k], 0);
    cudaMemcpyAsync(hand[k], mout[k], bytes, cudaMemcpyDeviceToHost, m_out);
    cudaEventRecord(handed[k], m_out);
}

void Stage::read(SessionState& ps, int i, int k, bool again, int64_t p, const int32_t* p3, const int32_t* bnd, int l0,
                 const std::vector<int>& tap_layers, int tail, bool read_last, int T, uint8_t* last) {
    const core::OnDevice on(dev);
    Model& lm = *model;
    const int n = lm.le;   // a middle card of a split stops at its own last layer
    const size_t bytes = (size_t) T * lm.g.n_embd * 2;
    const cudaStream_t ls = ps.stream;
    // lands beside the read of the chunk before
    cudaStreamWaitEvent(l_in, handed[k], 0);
    if (again) cudaStreamWaitEvent(l_in, lin_free[k], 0);
    cudaMemcpyAsync(lin[k], hand[k], bytes, cudaMemcpyHostToDevice, l_in);
    cudaEventRecord(lin_ready[k], l_in);
    // the read of its last layers; the rows of the drafter's target layers among them out for the ring's chunks
    cudaStreamWaitEvent(ls, lin_ready[k], 0);
    cudaMemcpyAsync(lm.cs.x, lin[k], bytes, cudaMemcpyDeviceToDevice, ls);
    cudaEventRecord(lin_free[k], ls);
    chunk_start(lm, ps, nullptr, nullptr, T, p3, bnd);
    cudaEventRecord(stage_ev[2 * (size_t) i], ls);
    int at = l0;
    if (tail >= 0) {
        for (size_t q = 0; q < tap_layers.size(); ++q) {
            const int tl = tap_layers[q];
            if (tl >= n) break;
            chunk_layers(lm, ps, T, p, at, tl + 1, nullptr, read_last);
            cudaMemcpyAsync(tap_rows[(size_t) tail * (size_t) n_taps + q], lm.cs.x, bytes, cudaMemcpyDeviceToHost, ls);
            at = tl + 1;
        }
        cudaEventRecord(taps_ready, ls);
    }
    chunk_layers(lm, ps, T, p, at, n, nullptr, read_last);
    if (last) cudaMemcpyAsync(last, lm.cs.x, (size_t) T * lm.g.n_embd * 2, cudaMemcpyDeviceToHost, ls);
    cudaEventRecord(stage_ev[2 * (size_t) i + 1], ls);
    cudaEventRecord(l_done[k], ls);
}

bool Stage::open(Model& main, int d, int l, const Weights& w, bool split, std::string& err, int layer_end) {
    cudaGetDevice(&main_dev);
    dev = d;
    lo = l;
    max_context = main.o.max_context;
    const Geometry& g = main.g;
    const size_t T = kChunk, H = (size_t) g.n_embd;
    const bool block = main.o.drafter == Drafter::Block;
    const BlockDrafter& bd = main.w.dflash;
    const int lend = layer_end > 0 ? layer_end : g.n_layers;
    // a card past the first stage keeps no drafter of its own; the layer ids and the ring window were copied onto it
    std::vector<int> targets = bd.target_layers;
    if (targets.empty() && main.hand != nullptr) targets = main.hand->taps;
    n_taps = (int) std::count_if(targets.begin(), targets.end(), [&](int t) { return t >= l && t < lend; });
    BlockDrafter probe;
    probe.present = block || bd.window > 0;
    probe.window = bd.window;
    const int n_tail = ring_tails(probe.present ? &probe : nullptr);
    {
        const core::OnDevice on(dev);
        Options o = main.o;
        if (split) {
            o.layer_begin = l;
            o.layer_end = layer_end;   // 0: through the last layer
        } else {
            o.max_context = kChunk;   // its decode scratch is never used: the stage reads prompt chunks only
            o.sessions = 1;
            o.spec = 0;
        }
        o.draft = false;
        o.drafter = Drafter::None;
        o.kv_pool = false;   // the stage's cells are its own (the main card's sessions back theirs from the main card's pool)
        o.vision = false;
        o.mmproj = {};
        Weights lw = w;
        lw.head = main.w.head;   // (the main card's: never read here; its type keeps MMQ from loading a kernel for it)
        lw.mtp = {};
        lw.dflash = {};
        model = make_model(g, lw, o, err);
        if (!model) return false;
        model->home = main.home;   // products plan as the card that holds layer 0, not as this stage's parent
        model->w.dflash.window = bd.window;
        model->w.dflash.target_layers = bd.target_layers.empty() ? targets : bd.target_layers;
        if (!model->ensure_chunk(err)) return false;
        if (split) {   // the landing residuals
            if (!arena.reserve(kSlots * T * H * 2 + 4096)) {
                err = "out of device memory for its landing buffers";
                return false;
            }
            for (uint16_t*& b : lin) b = arena.take<uint16_t>(T * H);
        }
        bool ok = true;
        for (cudaStream_t* s : {&l_in}) ok = ok && cudaStreamCreateWithFlags(s, cudaStreamNonBlocking) == cudaSuccess;
        for (cudaEvent_t* set : {lin_ready, lin_free, l_done})
            for (int k = 0; k < kSlots; ++k) ok = ok && cudaEventCreateWithFlags(&set[k], cudaEventDisableTiming) == cudaSuccess;
        ok = ok && cudaEventCreateWithFlags(&taps_ready, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            err = "cannot create its streams and events";
            return false;
        }
    }
    {
        const core::OnDevice on(main_dev);
        const size_t bytes = stage_main_bytes(g, block ? bd : BlockDrafter{});
        if (cudaMalloc(&main_mem, bytes) != cudaSuccess) {
            err = "out of device memory for its buffers on the main card";
            return false;
        }
        uint8_t* at = (uint8_t*) main_mem;
        for (uint16_t*& b : mout) { b = (uint16_t*) at; at += T * H * 2; }
        for (int j = 0; j < (n_tail ? n_tail + 1 : 0); ++j) { mtail.push_back((float*) at); at += T * H * 4; }
        bool ok = cudaStreamCreateWithFlags(&m_out, cudaStreamNonBlocking) == cudaSuccess;
        for (cudaEvent_t* set : {m_done, handed})
            for (int k = 0; k < kSlots; ++k) ok = ok && cudaEventCreateWithFlags(&set[k], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            err = "cannot create its streams and events";
            return false;
        }
    }
    uint8_t* positions = nullptr;
    bool ok = pin(positions, ((size_t) max_context * 3 + 4) * sizeof(int32_t));
    pos3 = (int32_t*) positions;
    for (int k = 0; k < kSlots; ++k) ok = ok && pin(hand[k], T * H * 2);
    tap_rows.assign((size_t) n_tail * n_taps, nullptr);
    for (uint8_t*& t : tap_rows) ok = ok && pin(t, T * H * 2);
    if (!ok) {
        err = "out of page-locked memory for its buffers";
        return false;
    }
    if (!state_in.init(main_dev, dev, kStatePiece, err)) return false;
    {   // a chunk's events
        const core::OnDevice on(dev);
        for (int j = 0; j < 2; ++j) {
            cudaEvent_t e = nullptr;
            if (cudaEventCreate(&e) != cudaSuccess) {
                err = "cannot create CUDA events";
                return false;
            }
            stage_ev.push_back(e);
        }
    }
    // prompt attention rounds as the card that holds layer 0, so a later card matches it
    kernels::gqa_prompt_plan_device(main.home);
    return true;
}

}  // namespace basalt::dense

TpHand::~TpHand() {
    const core::OnDevice on(peer_dev);
    mb.close();
    peer_model.reset();
}

bool attach_tp(Model& m, ModelPtr peer, int dev, int64_t chunk_tokens, std::string& err) {
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    // The wire-precision knob (read once; both cards run in this process): BASALT_TP_WIRE unset selects the
    // default bf16 (today's bits); fp32 crosses the raw fp32 partials (the wire's bytes only - the combine order
    // and the single rounding at the residual are the same). A SET value must be exactly bf16 or fp32: anything
    // else - including empty-but-set - fails here, loudly, never a silent fallback to the default.
    const char* wire = std::getenv("BASALT_TP_WIRE");
    const bool wire_f32 = wire != nullptr && std::strcmp(wire, "fp32") == 0;
    if (wire != nullptr && !wire_f32 && std::strcmp(wire, "bf16") != 0) {
        err = m.o.arch + ": tensor pair: BASALT_TP_WIRE must be bf16 or fp32" +
              (*wire == '\0' ? " (it is set but empty - unset it for the default, or set bf16/fp32)"
                             : " (got '" + std::string(wire) + "')");
        return false;
    }
    // The split exchange's fp32 sibling does not exist (the overlap schedule is parked, default OFF): refuse the
    // combination rather than silently keep those exchanges on the BF16 wire.
    if (wire_f32 && std::getenv("BASALT_TP_OVERLAP") != nullptr) {
        err = m.o.arch + ": tensor pair: BASALT_TP_WIRE=fp32 does not run with BASALT_TP_OVERLAP (the split "
                    "exchange has no fp32 form; the overlap schedule is parked)";
        return false;
    }
    auto h = std::make_unique<TpHand>();
    h->peer_model = std::move(peer);
    h->peer = h->peer_model.get();
    h->peer_dev = dev;
    h->wire_f32 = wire_f32;
    // one mailbox for the pair: two slots (a body's exchanges alternate between them), each big enough for a whole
    // prompt chunk's residual rows - the widest payload one exchange carries. The BF16 wire carries two bytes per
    // value; the fp32 wire carries four, so it first tries the doubled region (full mode) and - when that region
    // does not take a device payload - retries the measured-fit BF16-sized region with a payload-fit cap: the
    // exchanges whose fp32 payload fits the slot cross fp32 (decode windows always do), the rest stay BF16.
    const size_t bf16_slot = (size_t) chunk_tokens * (size_t) m.g.n_embd * 2;
    size_t slot_bytes = bf16_slot;
    bool have_mb = false;
    if (wire_f32) {
        std::string e1;
        if (h->mb.open(main_dev, dev, 2, bf16_slot * 2, e1) && h->mb.device_payload()) {
            slot_bytes = bf16_slot * 2;
            have_mb = true;
        }
        if (!have_mb) h->mb.close();   // open() falling back to pinned at the doubled size is not full mode
    }
    if (!have_mb) {
        if (!h->mb.open(main_dev, dev, 2, slot_bytes, err)) {
            err = m.o.arch + ": tensor pair: " + err;
            return false;
        }
        h->wire_capped = wire_f32;
    }
    h->peer->tp = h.get();
    h->peer->tp_rank = 1;
    const bool device_payload = h->mb.device_payload();   // before the move: h is null afterwards
    // the wire-state line IS the config line every measured number carries (the ABBA arms grep it per arm)
    std::string wire_state = !wire_f32 ? "wire bf16"
                            : !h->wire_capped ? "wire fp32 (full)"
                                              : "wire fp32 (capped: exchanges of up to " +
                                                    std::to_string(slot_bytes / 4) + " values cross fp32, larger stay bf16)";
    m.tp_own = std::move(h);
    m.tp = m.tp_own.get();
    m.tp_rank = 0;
    kernels::wgemm::plan_device(main_dev);   // the pair plans products as rank 0's (both ran under its device so far)
    basalt::log::info("basalt dense", "tensor pair: CUDA%d and CUDA%d run every layer half-wide; %lld MiB of exchange "
                          "slots (%zu x %zu), %s payload, %s", main_dev, dev, (long long) (2 * slot_bytes >> 20),
                      (long long) chunk_tokens, (size_t) m.g.n_embd, device_payload ? "device" : "pinned",
                      wire_state.c_str());
    return true;
}

bool tp_session(Model& m, SessionState& st, std::string& err) {
    // The peer's session must keep its cells and state whole: the KV pool's on-demand backing runs through the main
    // session's kv_back alone, so a pooled peer's elastic regions would never be backed (the adapter clears kv_pool
    // on rank 1's options; this guard pins the invariant).
    if (m.tp->peer->o.kv_pool) {
        err = m.o.arch + ": the tensor pair's rank 1 cannot take a pooled session (its cells would never back)";
        return false;
    }
    st.peer.reset(new SessionState());
    st.peer->dev = m.tp->peer_dev;
    const core::OnDevice on(m.tp->peer_dev);
    return init_state(*m.tp->peer, *st.peer, err);
}
