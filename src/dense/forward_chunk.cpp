// src/dense/forward_chunk.cpp - a prompt chunk of the dense stack: its start, its layers, its finish, and the block
// drafter's context from a chunk and from a window.
#include "forward_ops.hpp"

namespace basalt::dense {

void chunk_start(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, const int32_t* pos3,
                 const int32_t* bounds) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    const int32_t own[2] = {0, T};
    cudaMemcpyAsync(b.bounds, bounds ? bounds : own, sizeof own, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (tokens == nullptr && rows == nullptr) return;   // the residual is placed by the caller
    // the chunk's input rows in FP32 (tmp), then the BF16 residual (the BF16 embedding rows exactly)
    if (rows != nullptr) {
        cudaMemcpyAsync(b.tmp, rows, (size_t) T * H * sizeof(float), cudaMemcpyHostToDevice, s);
    } else {
        cudaMemcpyAsync(b.tok, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, T, H, b.tmp, s);
    }
    kernels::to_bf16(b.tmp, residual(b), (int64_t) T * H, s);
    // the drafter's history needs the chunk's inputs: its next-token embeddings are the chunk's own rows 1..T-1
    if (st.mtp_kc != nullptr) cudaMemcpyAsync(b.cat, b.tmp, (size_t) T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void chunk_layers(Model& m, SessionState& st, int T, int64_t pos, int l0, int l1, const BlockDrafter* taps, bool read_last,
                  int scan_l1, int first) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    const cudaStream_t s = st.stream;
    // A chunk gives no logits (a prompt's last token runs as a decode window), so the last layer's rows are read only by
    // a drafter: the MTP history takes every row's final hidden state, a block drafter the rows of its target layers.
    // When neither reads them, the last layer leaves only what the session keeps: an attention layer its cells; its FFN
    // is not run.
    const bool last_read = read_last || st.mtp_kc != nullptr ||
                           (taps && std::find(taps->target_layers.begin(), taps->target_layers.end(), g.n_layers - 1) !=
                                        taps->target_layers.end());
    // K/V streaming: the next attention layer that attends gets its earlier far cells staged meanwhile
    const int scan_end = scan_l1 > 0 ? scan_l1 : l1;   // the pair's drivers slice the layers but staging prefetch must
                                                       // still see the chunk's whole layer span
    const auto prefetch_from = [&](int il0) {
        if (m.stage.at >= pos) return;
        for (int j = il0; j < scan_end; ++j)
            if (w.layers[(size_t) j].kind == Mixer::Attention) {
                if (j < g.n_layers - 1 || last_read) stage_prefetch(m, st.far_kv[(size_t) m.attn_index[(size_t) j]], pos, s);
                return;
            }
    };
    prefetch_from(l0);
    size_t next_target = 0;
    if (taps)
        while (next_target < taps->target_layers.size() && taps->target_layers[next_target] < l0) ++next_target;
    for (int il = l0; il < l1; ++il) {
        const Layer& L = w.layers[(size_t) il];
        const bool unread = il == g.n_layers - 1 && !last_read;
        if (L.kind == Mixer::Gdn) {
            chunk_gdn(m, st, L, m.gdn_index[(size_t) il], T, s, first);
        } else {
            const int ai = m.attn_index[(size_t) il];
            chunk_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], unread,
                       st.far_kv[(size_t) ai], first);
            if (!unread) prefetch_from(il + 1);
        }
        if (unread) break;
        chunk_ffn(m, L, T, s, first);
        if (taps && next_target < taps->target_layers.size() && taps->target_layers[next_target] == il)
            chunk_tap(m, st, T, *taps, next_target++);
    }
}

// One layer's mixer (GDN or attention) over a row range, ending with its exchange begun.  `unread`: nothing reads
// the layer's rows, so only the K and V cells are made (no o-projection, no exchange).
void chunk_layer_mixer(Model& m, SessionState& st, const Layer& L, int il, int first, int T, int64_t pos, bool unread,
                       cudaStream_t s, bool defer = false, size_t* slot = nullptr) {
    if (L.kind == Mixer::Gdn) {
        chunk_gdn(m, st, L, m.gdn_index[(size_t) il], T, s, first, defer, slot);
        return;
    }
    const int ai = m.attn_index[(size_t) il];
    chunk_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], unread,
               st.far_kv[(size_t) ai], first, defer, slot);
}

// The next attention layer's far cells, staged once per layer (independent of the row range a body is split into).
void stage_prefetch_layer(Model& m, SessionState& st, int64_t pos, int il0, int scan_end, bool last_read) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    if (m.stage.at >= pos) return;
    for (int j = il0; j < scan_end; ++j)
        if (w.layers[(size_t) j].kind == Mixer::Attention) {
            if (j < g.n_layers - 1 || last_read) stage_prefetch(m, st.far_kv[(size_t) m.attn_index[(size_t) j]], pos, st.stream);
            return;
        }
}

void chunk_tap(Model& m, SessionState& st, int T, const BlockDrafter& taps, size_t j) {
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    const Linear& fc = taps.fc[j];
    kernels::to_f32(residual(b), b.xn, (int64_t) T * H, s);   // the target layer's rows for the drafter's fc
    chunk_act(m, b.xn, fc.type, H, T, s);
    gemm(m, fc, j == 0 ? b.dacc : b.tmp, T, s);
    if (j > 0) kernels::add_scaled(b.dacc, b.tmp, nullptr, (int64_t) T * H, s);
}

void block_ctx_chunk(Model& m, SessionState& st, const float* dacc, int n, int64_t pos) {
    const BlockDrafter& bd = m.w.dflash;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    kernels::rms_norm_rows(dacc, bd.hidden_norm, b.xn, n, H, bd.eps, s);
    chunk_act(m, b.xn, bd.layers[0].k.type, H, n, s);
    std::vector<int32_t> p3;
    text_positions(p3, n, pos, 0);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    kernels::RopeSpec rope = block_rope(bd);
    for (size_t l = 0; l < bd.layers.size(); ++l) {
        const BlockDrafter::Layer& D = bd.layers[l];
        gemm(m, D.k, b.k, n, s);
        gemm(m, D.v, b.v, n, s);
        kernels::attn_qk_prepare(nullptr, b.k, b.v, nullptr, D.k_norm, bd.eps, rope, b.pos, n, 0, bd.n_kv, nullptr,
                                 st.dk[l], st.dv[l], pos, s, bd.head_dim, false, st.dctx_cap);
    }
}

bool chunk_finish(Model& m, SessionState& st, int T, int64_t pos, std::string& err, const int32_t* pos3) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    if (m.o.drafter == Drafter::Block) block_ctx_chunk(m, st, b.dacc, T, pos);   // the chunk's rows become its context
    if (!cuda_ok("dense chunk", err)) return false;
    if (st.mtp_kc == nullptr) return true;
    // the drafter's pairs (main's normed row at cell c, the input row at c + 1): the waiting tail first
    kernels::rms_norm_rows(residual(b), w.out_norm, b.hn + H, T, H, g.eps, s);
    const bool tail = st.tail_cell == pos - 1 && pos > 0;
    const int32_t prev_tail[3] = {st.tail_pos3[0], st.tail_pos3[1], st.tail_pos3[2]};
    if (tail) cudaMemcpyAsync(b.hn, st.tail, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(st.tail, b.hn + (size_t) T * H, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    st.tail_cell = pos + T - 1;
    if (pos3 != nullptr) {
        const int32_t* last = pos3 + (size_t) (T - 1) * 3;
        st.tail_pos3[0] = last[0];
        st.tail_pos3[1] = last[1];
        st.tail_pos3[2] = last[2];
    } else {
        st.tail_pos3[0] = st.tail_pos3[1] = st.tail_pos3[2] = (int32_t) (pos + T - 1 + st.rope_delta);
    }
    // the embeddings moved past the normed rows: emb rows [T][H] at b.cat, normed rows at b.hn (+H when no tail)
    const int n = tail ? T : T - 1;
    if (n <= 0) return true;
    std::vector<int32_t> mtp_pos3;
    if (pos3 != nullptr) {
        mtp_pos3.resize((size_t) n * 3);
        size_t dst = 0;
        if (tail) {
            mtp_pos3[0] = prev_tail[0];
            mtp_pos3[1] = prev_tail[1];
            mtp_pos3[2] = prev_tail[2];
            dst = 3;
        }
        if (T > 1) std::copy(pos3, pos3 + (size_t) (T - 1) * 3, mtp_pos3.data() + dst);
    }
    return mtp_chunk(m, st, tail ? b.hn : b.hn + H, nullptr, tail ? b.cat : b.cat + H, n, tail ? pos - 1 : pos, err,
                     pos3 != nullptr ? mtp_pos3.data() : nullptr);
}

bool forward_chunk(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, int64_t pos,
                   const int32_t* pos3, std::string& err, bool paced) {
    if (m.split) return split_chunk(m, st, tokens, rows, T, pos, pos3, err);
    if (m.tp) {   // the pair: both cards run the whole chunk half-wide; the products' sums meet over the mailbox
        if (m.tp->mb.hang_reported()) {
            err = "dense tp: an earlier exchange diverged; the pair's results have split";
            return false;
        }
        {
            // the peer's chunk scratch must live on its own card
            const core::OnDevice on(m.tp->peer_dev);
            if (!m.tp->peer->ensure_chunk(err)) return false;
        }
        if (!m.ensure_chunk(err)) return false;
        m.tp->epi[0] = m.tp->epi[1] = 0;
        {
            const core::OnDevice on(m.tp->peer_dev);
            chunk_start(*m.tp->peer, *st.peer, tokens, rows, T, pos3);
        }
        chunk_start(m, st, tokens, rows, T, pos3);
        // the layer bodies interleave across the cards: a card's queue only ever holds one layer's kernels, so the
        // enqueue thread cannot block on a full stream while its peer's matching exchange still waits to be queued
        // (a stream's pending-launch capacity is finite; a whole eager chunk's body exceeds it).  The paced slicing
        // stays off for the pair: the per-layer interleaving is the pacing (a card's queue holds one layer at a time).
        const bool block = m.o.drafter == Drafter::Block;
        // the last layer's rows are read alike on both cards or on neither: rank 0's drafter decides (its state
        // alone carries mtp_kc or the taps), and the peer's body must queue the same exchanges - a read on one
        // card only leaves its o-projection and FFN-down rounds unpaired (the peer takes the cells-only exit)
        const bool read_last =
            st.mtp_kc != nullptr ||
            (block && std::find(m.w.dflash.target_layers.begin(), m.w.dflash.target_layers.end(), m.g.n_layers - 1) !=
                          m.w.dflash.target_layers.end());
        const cudaStream_t s = st.stream;
        const BlockDrafter* taps = block ? &m.w.dflash : nullptr;
        const int split = prefill_overlap_split(T);
        size_t next_target = 0;
        if (taps)
            while (next_target < taps->target_layers.size() && taps->target_layers[next_target] < 0) ++next_target;
        if (split > 0) {
            // The overlap, with real lanes: each layer's mixer and FFN run as two row halves, and each card's
            // mailbox combines (wait, pull, residual add) run on that card's SIDE stream - the finished half's
            // pull moves beside the main stream's compute. The exchange kernels' grids are SM-capped
            // (BASALT_TP_GRID_BPSM): a capped pull coexists with compute on the machine; at the full grid the
            // exchange owns every SM and the schedule serialises (the 11-23 measurement, 2.3x worse).
            // Events gate the lanes in pairs - every record is followed by its waits at the same enqueue
            // point, so the objects reuse across layers: 0-3 publish done (main -> side), 4-7 combine done
            // (side -> main). A combine's gate is waited where those rows are next read: the half's FFN
            // after its mixer combine, the next layer's mixer halves after this layer's FFN combines, the
            // drafter's taps after both. Rank 1's op of every pair is enqueued first, as everywhere else.
            // BASALT_TP_NO_SIDE=1 keeps the schedule but pulls on the main streams: no hiding, only doubled
            // rounds (the 11-23 regression, kept as the switch matrix's old arm).
            const bool lanes = std::getenv("BASALT_TP_NO_SIDE") == nullptr;
            const int firsts[2] = {0, split};
            const int counts[2] = {split, T - split};
            const int64_t nh[2] = {(int64_t) counts[0] * m.g.n_embd, (int64_t) counts[1] * m.g.n_embd};
            const cudaStream_t ps = st.peer->stream;
            const cudaStream_t pside = lanes ? st.peer->side : ps;
            const cudaStream_t sside = lanes ? st.side : s;
            uint16_t* res0 = const_cast<uint16_t*>(residual(m.cs));
            uint16_t* pres0 = const_cast<uint16_t*>(residual(m.tp->peer->cs));
            const int64_t H = m.g.n_embd;
            bool ev_ok = true;
            const auto fork = [&](int gi) {   // this card's publish is done: its side lane may pull
                {
                    const core::OnDevice on(m.tp->peer_dev);
                    ev_ok = ev_ok && cudaEventRecord(st.peer->tp_e[gi], ps) == cudaSuccess &&
                            cudaStreamWaitEvent(pside, st.peer->tp_e[gi], 0) == cudaSuccess;
                }
                ev_ok = ev_ok && cudaEventRecord(st.tp_e[gi], s) == cudaSuccess &&
                        cudaStreamWaitEvent(sside, st.tp_e[gi], 0) == cudaSuccess;
            };
            const auto fin = [&](size_t slot, int h, int gi) {   // the pull on the lanes; record its gate
                {
                    const core::OnDevice on(m.tp->peer_dev);
                    tp_chunk_finish(*m.tp->peer, slot, pres0 + (size_t) firsts[h] * H, nh[h], pside);
                    ev_ok = ev_ok && cudaEventRecord(st.peer->tp_e[gi], pside) == cudaSuccess;
                }
                tp_chunk_finish(m, slot, res0 + (size_t) firsts[h] * H, nh[h], sside);
                ev_ok = ev_ok && cudaEventRecord(st.tp_e[gi], sside) == cudaSuccess;
            };
            const auto gate = [&](int gi) {   // the main streams wait a recorded combine before reading rows
                {
                    const core::OnDevice on(m.tp->peer_dev);
                    ev_ok = ev_ok && cudaStreamWaitEvent(ps, st.peer->tp_e[gi], 0) == cudaSuccess;
                }
                ev_ok = ev_ok && cudaStreamWaitEvent(s, st.tp_e[gi], 0) == cudaSuccess;
            };
            bool exchanged_last = false;
            for (int il = 0; il < m.g.n_layers; ++il) {
                const bool unread = (il == m.g.n_layers - 1) && !read_last;
                if (il > 0 && exchanged_last) gate(6);   // this half's mixer reads rows the last FFN's combine A completes
                // stage the next attention layer's far cells once per layer: the staging depends only on the chunk,
                // not on the row range
                if (il + 1 < m.g.n_layers) {
                    const core::OnDevice on(m.tp->peer_dev);
                    stage_prefetch_layer(*m.tp->peer, *st.peer, pos, il + 1, m.g.n_layers, read_last);
                }
                stage_prefetch_layer(m, st, pos, il + 1, m.g.n_layers, read_last);
                size_t slot_mixer[2] = {0, 0};
                {
                    const core::OnDevice on(m.tp->peer_dev);
                    chunk_layer_mixer(*m.tp->peer, *st.peer, m.tp->peer->w.layers[(size_t) il], il, firsts[0],
                                      counts[0], pos, unread, ps, !unread, &slot_mixer[0]);
                }
                chunk_layer_mixer(m, st, m.w.layers[(size_t) il], il, firsts[0], counts[0], pos, unread, s,
                                  !unread, &slot_mixer[0]);
                if (!unread) fork(0);
                if (exchanged_last) gate(7);   // half B's mixer: the last FFN's combine B (enqueued after A's begin: pipelined)
                {
                    const core::OnDevice on(m.tp->peer_dev);
                    chunk_layer_mixer(*m.tp->peer, *st.peer, m.tp->peer->w.layers[(size_t) il], il, firsts[1],
                                      counts[1], pos, unread, ps, !unread, &slot_mixer[1]);
                }
                chunk_layer_mixer(m, st, m.w.layers[(size_t) il], il, firsts[1], counts[1], pos, unread, s, !unread,
                                  &slot_mixer[1]);
                if (!unread) {
                    fork(1);
                    fin(slot_mixer[0], 0, 4);
                    fin(slot_mixer[1], 1, 5);
                }
                if (unread) { exchanged_last = false; break; }
                gate(4);   // FFN A reads half A's residual rows
                size_t slot_ffn[2] = {0, 0};
                {
                    const core::OnDevice on(m.tp->peer_dev);
                    chunk_ffn(*m.tp->peer, m.tp->peer->w.layers[(size_t) il], counts[0], ps, firsts[0], true,
                              &slot_ffn[0]);
                }
                chunk_ffn(m, m.w.layers[(size_t) il], counts[0], s, firsts[0], true, &slot_ffn[0]);
                fork(2);
                gate(5);   // FFN B reads half B's residual rows
                {
                    const core::OnDevice on(m.tp->peer_dev);
                    chunk_ffn(*m.tp->peer, m.tp->peer->w.layers[(size_t) il], counts[1], ps, firsts[1], true,
                              &slot_ffn[1]);
                }
                chunk_ffn(m, m.w.layers[(size_t) il], counts[1], s, firsts[1], true, &slot_ffn[1]);
                fork(3);
                fin(slot_ffn[0], 0, 6);
                fin(slot_ffn[1], 1, 7);
                exchanged_last = true;
                // the block drafter's features come off the completed residual, so they wait both halves' FFN
                // rounds (rank 0 alone carries the taps)
                if (block && taps && next_target < taps->target_layers.size() &&
                    taps->target_layers[next_target] == il) {
                    gate(6);
                    gate(7);
                    const core::OnDevice on(m.tp_rank == 0 ? 0 : 1);
                    chunk_tap(m, st, T, *taps, next_target++);
                }
            }
            if (exchanged_last) { gate(6); gate(7); }   // chunk_finish reads the residual
            if (!ev_ok) {
                err = "dense tp: the pull lanes' events failed";
                m.tp->mb.poison();
                return false;
            }
        } else {
            for (int il = 0; il < m.g.n_layers; ++il) {
                {
                    const core::OnDevice on(m.tp->peer_dev);
                    chunk_layers(*m.tp->peer, *st.peer, T, pos, il, il + 1, nullptr, read_last, m.g.n_layers);
                }
                chunk_layers(m, st, T, pos, il, il + 1, block ? &m.w.dflash : nullptr, read_last, m.g.n_layers);
            }
        }
        if (m.tp->epi[0] != m.tp->epi[1]) {
            err = "dense tp: chunk T=" + std::to_string(T) + " pos=" + std::to_string((long long) pos) + ": cards queued " +
                  std::to_string((int) m.tp->epi[1]) + " and " + std::to_string((int) m.tp->epi[0]) + " exchanges (not lockstep)";
            m.tp->mb.poison();
            return false;
        }
        if (m.tp->epi[0] & 1) {   // the two slots alternate across the chunk's reset: an odd count reuses a slot back to back
            err = "dense tp: chunk T=" + std::to_string(T) + ": a body must queue an even number of exchanges";
            m.tp->mb.poison();
            return false;
        }
        if (m.tp->mb.hang_reported()) {   // an exchange failed to enqueue: the rounds already queued no longer pair
            err = "dense tp: an exchange diverged while the chunk was enqueued";
            return false;
        }
        if (!cuda_ok("dense tp chunk", err)) return false;
        // the block drafter's context: the chunk's rows become its ring cells on rank 0 (its projections post no
        // exchanges, and the residual the taps read is the pair's combined one). The MTP drafter's history stays
        // unwired on a pair: its products would post exchanges only rank 0 queues (the load refuses it).
        if (block && !chunk_finish(m, st, T, pos, err, pos3)) return false;
        return true;
    }
    if (!m.ensure_chunk(err)) return false;
    chunk_start(m, st, tokens, rows, T, pos3);
    const BlockDrafter* taps = m.o.drafter == Drafter::Block ? &m.w.dflash : nullptr;
    if (!paced) {
        chunk_layers(m, st, T, pos, 0, m.g.n_layers, taps);
    } else {
        constexpr int kSlice = 2;   // layers a slice launches
        for (int l0 = 0, i = 0; l0 < m.g.n_layers; l0 += kSlice, ++i) {
            if (i >= 2) cudaEventSynchronize(m.pace[i % 2]);   // the slice before the last has run
            // the slice's share of the step budget: its rows times its part of the layers
            const int64_t cost = ((int64_t) T * std::min(kSlice, m.g.n_layers - l0) + m.g.n_layers - 1) / m.g.n_layers;
            model::beside_take(cost);
            chunk_layers(m, st, T, pos, l0, std::min(m.g.n_layers, l0 + kSlice), taps);
            cudaEventRecord(m.pace[i % 2], st.stream);
        }
    }
    return chunk_finish(m, st, T, pos, err, pos3);
}

bool block_ctx_window(Model& m, SessionState& st, int n, int64_t pos, std::string& err) {
    if (n <= 0 || n > kWindow) {
        err = "block drafter context: invalid row count";
        return false;
    }
    const BlockDrafter& bd = m.bd_dec;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    const int32_t bounds[2] = {0, n}, first[2] = {(int32_t) pos, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    int32_t p3[kWindow * 3];
    for (int t = 0; t < n; ++t) p3[t * 3] = p3[t * 3 + 1] = p3[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(b.bpos, p3, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    bool all_wg = on_wg(bd.layers[0].k.type);
    for (const BlockDrafter::Layer& D : bd.layers)
        all_wg = all_wg && D.k.type == bd.layers[0].k.type && D.v.type == bd.layers[0].k.type;
    const kernels::RopeSpec rope = block_rope(bd);
    auto run_body = [&]() {
        kernels::PdlScope pdl(true, true);
        const void* xq = wnorm(m, st.dacc, bd.hidden_norm, all_wg ? nullptr : b.xn, bd.layers[0].k.type, H, n, bd.eps, s);
        for (size_t l = 0; l < bd.layers.size(); ++l) {
            const BlockDrafter::Layer& D = bd.layers[l];
            prod_group(m, all_wg ? nullptr : b.xn, xq, D.k.type, {{&D.k, b.bk}, {&D.v, b.bv}}, n, s);
            kernels::attn_qk_prepare(nullptr, b.bk, b.bv, nullptr, D.k_norm, bd.eps, rope, b.bpos, n, 0, bd.n_kv, nullptr,
                                     st.dk[l], st.dv[l], pos, s, bd.head_dim, false, st.dctx_cap, b.pos0);
        }
    };
    cudaGraphExec_t& ge = st.bctx_wg[n];
    if (ge) {
        if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("block drafter context graph", err) && false;
        if (m.ws_done) cudaEventRecord(m.ws_done, s);
        return cuda_ok("block drafter context", err);
    }
    run_body();
    if (!cuda_ok("block drafter context", err)) return false;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        run_body();
        if (cudaStreamEndCapture(s, &graph) == cudaSuccess && cudaGraphInstantiate(&ge, graph, 0) == cudaSuccess) {
            cudaGraphDestroy(graph);
        } else {
            if (graph) cudaGraphDestroy(graph);
            ge = nullptr;
        }
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("block drafter context", err);
}

}  // namespace basalt::dense
