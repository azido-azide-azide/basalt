#include "common.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cuda.h>
#include <basalt/model/tp_link.hpp>
#include <vector>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// Whether the zero-doorbell graph is right for the next window: only while every expert of [lb_, le_) is in VRAM
// now (the host table is the one the device copy was uploaded from).  A stage with a device-planned tail changes its
// commit's form with its graphs, so the last commit is settled in the old form first.
bool Verifier::refresh_ar(std::string& err) {
    // TP=2: no short-circuit - a half-sharded expert set has this card's own table cold for the peer's
    // experts, so the per-window re-evaluation must be able to flip ar_off_ (lifecycle no longer forces
    // all_resident_ on tp_sync_ either).
    if (!all_resident_ || ar_forced_ || hits_.h_res == nullptr || g_ == nullptr) return true;
    const int64_t ne = g_->n_expert;
    const int32_t* r = hits_.h_res + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off == ar_off_) return true;
    if (dm_ != nullptr && !settle_commit(err)) return false;
    ar_off_ = off;
    basalt::log::info("basalt verify", "layers [%lld, %lld) %s", (long long) lb_,
                 (long long) (le_ < 0 ? g_->n_layers : le_),
                 !off ? "are 100% VRAM resident again: the zero-doorbell graph"
                 : dm_ != nullptr ? "have experts out of VRAM: the doorbell graph runs the windows, its MoE tail planned on the device"
                                  : "have experts out of VRAM: the doorbell graph runs the windows, its experts planned on the host");
    return true;
}

// --exp ple_dev, decided before the first graph that reads PLE rows: they gather on the device or copy the host's
void Verifier::pick_ple_dev() {
    if (ple_dev_tried_ || ss_ == nullptr || !ss_->ple.ready() || !ple_stage()) return;
    ple_dev_tried_ = true;
    if (basalt::core::exp_flag("ple_dev", 0) == 0) return;
    std::string why;
    ple_dev_ = basalt::kernels::ple_dev_get(*ss_->ple.table, ss_->ple.consts, why);
    if (ple_dev_ == nullptr) basalt::log::warn("basalt ple", "device gather off: %s", why.c_str());
}

bool Verifier::capture(int T, std::string& err) {
    const OnDevice on_device(device_);
    pick_ple_dev();
    cudaGraphExec_t& exec_t = ar_off_ ? exec_nr_[T] : exec_[T];
    bool& stale_t = ar_off_ ? stale_nr_[T] : stale_[T];
    if (exec_t != nullptr && !stale_t) return true;
    const bool pdl_try = basalt::kernels::pdl_requested() && !pdl_off_;
    // a window that does not capture or instantiate with programmatic dependent launch is captured again without it
    auto retry_plain = [&](const std::string& why) {
        basalt::log::warn("basalt verify", "the %d-token window failed with programmatic dependent launch (%s): capturing it without", T,
                     why.c_str());
        (void) cudaGetLastError();
        pdl_off_ = true;
        if (exec_t != nullptr) cudaGraphExecDestroy(exec_t);
        exec_t = nullptr;
        stale_t = false;
        return capture(T, err);
    };
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    pdl_rec_ = pdl_try;
    basalt::kernels::pdl_count() = 0;
    const bool ok = record_window(T, cs_, rerr);
    pdl_rec_ = false;
    const long pdl_n = basalt::kernels::pdl_count();
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        if (pdl_try) return retry_plain(rerr);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ce));
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool updated = exec_t != nullptr && stale_t;
    {   // v76 DIAG: which kernels did THIS rank capture into its T-window
        char dotp[160];
        std::snprintf(dotp, sizeof(dotp), "/tmp/basalt_dot_T%d_r%d.dot", T, tp_rank_);
        (void) cudaGraphDebugDotPrint(graph, dotp, cudaGraphDebugDotFlagsVerbose);
    }
    {   // v78 DIAG: reconcile baked head-node params (graph AND exec) with the live TpSync
        size_t nn = 0;
        if (cudaGraphGetNodes(graph, nullptr, &nn) == cudaSuccess && nn > 0 && nn < 4096) {
            std::vector<cudaGraphNode_t> nodes(nn);
            if (cudaGraphGetNodes(graph, nodes.data(), &nn) == cudaSuccess) {
                for (cudaGraphNode_t nd : nodes) {
                    cudaGraphNodeType ty{};
                    if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess || ty != cudaGraphNodeTypeKernel) continue;
                    cudaKernelNodeParams kp{};
                    if (cudaGraphKernelNodeGetParams(nd, &kp) != cudaSuccess) continue;
                    const bool fin = basalt::model::tp_head_is_finish_kernel((const void*) kp.func);
                    const bool psh = basalt::model::tp_head_is_push_kernel((const void*) kp.func);
                    if (!fin && !psh) continue;
                    const int i_ep = fin ? 9 : 7, i_sig = fin ? 10 : 8, i_arr = fin ? 11 : 9;
                    void* g_ep = (kp.kernelParams && kp.kernelParams[i_ep]) ? *(void**) kp.kernelParams[i_ep] : nullptr;
                    void* g_sig = (kp.kernelParams && kp.kernelParams[i_sig]) ? *(void**) kp.kernelParams[i_sig] : nullptr;
                    // the exec copies node params verbatim at instantiate/update: graph params decide.
                    void* x_ep = g_ep, *x_sig = g_sig;
                    std::fprintf(stderr, "v78 NODE %s T=%d rank=%d graph{ep=%p sig=%p} live{ep=%p sig=%p arr=%p}\n",
                                 fin ? "finish" : "push", T, tp_rank_, g_ep, g_sig,
                                 tp_sync_ ? (void*) tp_sync_->head_epoch : nullptr,
                                 tp_sync_ ? (void*) tp_sync_->head_sig : nullptr,
                                 tp_sync_ ? (void*) tp_sync_->head_arrive : nullptr);
                    std::fflush(stderr);
                }
            }
        }
    }
    const cudaError_t ie = place_graph(exec_t, stale_t, graph, cudaGraphInstantiateFlagUseNodePriority) ? cudaSuccess : cudaGetLastError();
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ie));
        err = std::string("verify: instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (updated) return true;   // (a graph pointed at another session: no new capture to report)
    if (pdl_try)
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s), %ld programmatic "
                             "dependent launches", T, cudaGetErrorString(ue), cudaGetErrorString(us), pdl_n);
    else
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s)", T,
                     cudaGetErrorString(ue), cudaGetErrorString(us));
    return true;
}

bool Verifier::place_graph(cudaGraphExec_t& ex, bool& stale, cudaGraph_t graph, unsigned long long flags) {
    if (ex != nullptr && stale) {
        stale = false;
        cudaGraphExecUpdateResultInfo info{};
        if (cudaGraphExecUpdate(ex, graph, &info) == cudaSuccess) return true;
        (void) cudaGetLastError();   // not the same work (the driver says why in info): a new instance
        cudaGraphExecDestroy(ex);
        ex = nullptr;
    }
    stale = false;
    if (ex != nullptr) return true;
    return cudaGraphInstantiateWithFlags(&ex, graph, flags) == cudaSuccess;
}

}  // namespace basalt::core
