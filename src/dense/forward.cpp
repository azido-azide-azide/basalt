// src/dense/forward.cpp - a decode window of the dense stack: its commit, its layers' body, and its launch as a graph.
#include "forward_ops.hpp"

namespace basalt::dense {

void commit_window(Model& m, SessionState& st, int n, cudaStream_t s, bool conv_only) {
    const Geometry& g = m.g;
    const int C = g.conv_channels();
    if (m.n_gdn == 0 || n <= 0) return;
    cudaMemcpyAsync(st.n_keep, &n, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    kernels::GdnCommitLayers a;
    a.state = st.gdn;
    const WindowScratch& b = m.ws;
    a.h = b.rec_h + (size_t) st.rec_row * C;
    a.qkv = b.rec_qkv + (size_t) st.rec_row * C;
    a.gate = b.rec_gate + (size_t) st.rec_row * g.gdn_v_heads;
    a.beta = b.rec_beta + (size_t) st.rec_row * g.gdn_v_heads;
    a.state_stride = st.gdn_floats;
    a.h_stride = (size_t) m.rows * C;
    a.gb_stride = (size_t) m.rows * g.gdn_v_heads;
    a.C = C;
    a.h_k = g.gdn_k_heads;
    a.h_v = g.gdn_v_heads;
    a.n_layers = m.n_gdn;
    a.n_keep = st.n_keep;
    a.conv_only = conv_only ? 1 : 0;
    kernels::gdn_commit_layers(a, s, 64, n);
    if (m.commit_n < m.commit_ev.size()) cudaEventRecord(m.commit_ev[m.commit_n++], s);
    else cudaStreamSynchronize(s);   // (more commits than events between two windows: this one lands before the next)
}

namespace {

// The window's work on the device, all of it from device inputs (tokens, positions, rows, first cell), so it can be
// captured once per row count and replayed at any position.
void window_body(Model& m, SessionState& st, int T, int64_t pos, const kernels::DraftTree* tree = nullptr) {
    const Geometry& g = m.g;
    const Weights& w = m.wd;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    kernels::PdlScope pdl(true);   // the window gemm and its packs start early: their weights are read meanwhile
    if (m.lb == 0) embed_rows(m, b.tok, T, s);
    window_layers(m, T, st.dacc, [&](int il) {
        const Layer& L = w.layers[(size_t) il];
        if (L.kind == Mixer::Gdn) {
            win_gdn(m, st, L, m.gdn_index[(size_t) il], T, s, tree ? tree->parent : nullptr);
        } else {
            const int ai = m.attn_index[(size_t) il];
            win_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], st.far_kv[(size_t) ai],
                     tree ? tree->mask : nullptr);
        }
        win_ffn(m, L, T, s);
    }, s);
    if (m.lb > 0 || m.tp_rank) return;   // the second card of a split has no head; the pair's rank 1 keeps the sampling
    const bool need_xn = st.hid != nullptr || !on_wg(w.head.type);
    prod(m, w.head, wnorm(m, b.x, w.out_norm, need_xn ? b.xn : nullptr, w.head.type, H, T, g.eps, s), st.logits, T, s);
    if (st.hid) cudaMemcpyAsync(st.hid, b.xn, (size_t) T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);   // the drafter's
}

}  // namespace

namespace {

// One card's window: its inputs uploaded, then its graph for T rows (the first window of T rows runs as launched, then is
// captured for the next ones).  `tokens` null: the card takes its rows from the other (a split's second card).
// `launch` false: stage and capture only, do not run the graph (a tensor pair's driver captures both cards' graphs
// before launching either - an exchange spins for its peer).
bool launch_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                   std::string& err, const kernels::DraftTree* tree = nullptr, bool launch = true) {
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    auto cuda_fail = [&](const char* what, cudaError_t e) {
        err = std::string(what) + ": " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    };
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);
    const int32_t bounds[2] = {0, T}, first[2] = {(int32_t) pos, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    if (tokens) cudaMemcpyAsync(b.tok, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    // a one-row window writes the other state buffer (st.alt_ready); the graph is the one of the buffer in use
    st.alt_ready = T == 1 && st.gdn_alt != nullptr;
    st.rec_row = 0;   // a lone window's GDN rows from the window scratch's first row
    cudaGraphExec_t& wg = (tree ? st.tree_wg : st.wg)[st.gdn != st.gdn_first ? 1 : 0][T];
    if (wg) {
        if (launch) {
            if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess)
                return cuda_fail("dense window graph", e);
        }
        return cuda_ok("dense window", err);
    }
    // The first window of T rows runs as launched, then is captured for the next ones.  A layer split's window waits on the
    // other card's inside its graph: it is captured first and only its graph runs, so no kernel loads lazily (which waits for
    // the card to idle) while a wait holds the card.
    const bool split = m.hand != nullptr || m.tp != nullptr;   // a TP pair too: its first step must only be captured (its exchanges spin on the peer)
    if (!split) {
        window_body(m, st, T, pos, tree);
        if (!cuda_ok("dense window", err)) return false;
    }
    cudaGraph_t graph = nullptr;
    if (const cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed); e != cudaSuccess)
        return cuda_fail("dense window capture", e);
    window_body(m, st, T, pos, tree);
    const cudaError_t ec = cudaStreamEndCapture(s, &graph);
    const cudaError_t ei = ec == cudaSuccess ? cudaGraphInstantiate(&wg, graph, 0) : ec;
    if (ei != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        wg = nullptr;
        return cuda_fail("dense window capture", ei);
    }
    cudaGraphDestroy(graph);
    if (split && launch) {
        if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess)
            return cuda_fail("dense window graph", e);
    }
    return cuda_ok("dense window", err);
}

// A pair's cached window graph for this row count (null when launch_window has not captured one yet). The TP
// driver captures both cards' graphs before launching either: an exchange spins for its peer, and capturing the
// second card's graph while the first one's already runs would hold that spin for the whole capture.
cudaGraphExec_t* window_graph(Model& m, SessionState& st, int T, const kernels::DraftTree* tree = nullptr) {
    cudaGraphExec_t& wg = (tree ? st.tree_wg : st.wg)[st.gdn != st.gdn_first ? 1 : 0][T];
    return wg ? &wg : nullptr;
}

}  // namespace

// The pair's drivers queue each card's step on its own stream and never join them with an event: the mailbox's
// per-round waits are the pair's only true dependencies (a card's exchange kernel cannot pass its peer's round), and
// an event would have to live on one card's context while recorded on the other's - which CUDA refuses.
bool forward_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                    std::string& err, const kernels::DraftTree* tree) {
    if (m.tp) {   // the pair runs the same window half-wide on each card; the products' sums meet over the mailbox.
                  // Rank 1 first (its graph's exchanges wait for rank 0's flags, so it may queue behind them freely).
        if (m.tp->mb.hang_reported()) {
            err = "dense tp: an earlier exchange diverged; the pair's results have split";
            return false;
        }
        m.tp->epi[0] = m.tp->epi[1] = 0;
        {
            const core::OnDevice on(m.tp->peer_dev);
            if (!launch_window(*m.tp->peer, *st.peer, tokens, T, pos, pos3, err, tree, false)) return false;
        }
        if (!launch_window(m, st, tokens, T, pos, pos3, err, tree, false)) return false;
        if (m.tp->epi[0] != m.tp->epi[1]) {
            err = "dense tp: window T=" + std::to_string(T) + " pos=" + std::to_string((long long) pos) + ": cards queued " +
                  std::to_string((int) m.tp->epi[1]) + " and " + std::to_string((int) m.tp->epi[0]) + " exchanges (not lockstep)";
            m.tp->mb.poison();
            return false;
        }
        if (m.tp->epi[0] & 1) {   // the two slots alternate across the window's reset: an odd count reuses a slot back to back
            err = "dense tp: window T=" + std::to_string(T) + ": a body must queue an even number of exchanges";
            m.tp->mb.poison();
            return false;
        }
        if (m.tp->mb.hang_reported()) {   // an exchange failed while the graphs were captured: launching would wedge the pair
            err = "dense tp: an exchange diverged while the window's graphs were captured";
            return false;
        }
        {
            // both cards' graphs exist and both hosts finished queueing: queue back to back
            const core::OnDevice on(m.tp->peer_dev);
            const cudaError_t e = core::window_sync::timed_graph_launch(*window_graph(*m.tp->peer, *st.peer, T, tree),
                                                                        st.peer->stream);
            if (e != cudaSuccess) {
                err = std::string("dense tp peer window graph") + ": " + cudaGetErrorString(e);
                (void) cudaGetLastError();
                return false;
            }
        }
        const cudaError_t e = core::window_sync::timed_graph_launch(*window_graph(m, st, T, tree), st.stream);
        if (e != cudaSuccess) {
            err = std::string("dense tp window graph") + ": " + cudaGetErrorString(e);
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }
    if (m.split) {   // the later cards' graphs first: each waits for the residual from the card before it
        lower_flags(*m.hand);
        if (m.split_model->hand != nullptr && m.split_model->hand != m.hand) lower_flags(*m.split_model->hand);
        const core::OnDevice on(m.split_dev);
        if (!forward_window(*m.split_model, *st.peer, nullptr, T, pos, pos3, err, tree)) return false;
    }
    return launch_window(m, st, tokens, T, pos, pos3, err, tree);
}

}  // namespace basalt::dense
