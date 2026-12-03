#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

#include "structs.h"

namespace topk_select_fp32_cluster {

template<typename Config>
void run_topk_select_kernel(const TopkSelectArgs &args);

// Run the cluster kernel when it serves `args` (int32 indices) and return whether it did.
bool try_run_topk_select_kernel(const TopkSelectArgs &args);

}   // topk_select_fp32_cluster
