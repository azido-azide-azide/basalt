// include/basalt/models/qwen4exp/serve/usage_counts.hpp - whether the engine counts expert usage for the adaptive tier (host only).
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// Usage is counted when the adaptive tier can swap: one card only while an expert is not resident; on a layer split
/// also while the elastic KV can evict experts (kv_floor > 0).  Tensor mode counts them always: every expert is
/// resident on both cards, so the counts are not swaps' business there - they are the deal's re-deal signal.
inline bool usage_counts_wanted(int64_t adapt_every, int64_t adapt_swaps, bool all_resident, bool multi_gpu,
                                int64_t kv_floor, bool tp = false) {
    if (tp) return true;
    return adapt_every > 0 && adapt_swaps > 0 && (!all_resident || (multi_gpu && kv_floor > 0));
}

}  // namespace basalt::models::qwen4exp::serve
