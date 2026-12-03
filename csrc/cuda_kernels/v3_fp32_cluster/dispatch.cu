#include "topk_select.cuh"

namespace topk_select_fp32_cluster {

// Variants for vocab sizes whose visit order spans 131072 positions (DeepSeek-V4's 129280 among
// them). Each row takes one cluster of CLUSTER_SIZE CTAs of NUM_THREADS threads.
template<uint32_t CLUSTER_SIZE, uint32_t NUM_THREADS, uint32_t TARGET_OCCUPANCY, bool RETURN_VALUE>
using Vocab128kConfig = ClusterConfig<CLUSTER_SIZE, NUM_THREADS, TARGET_OCCUPANCY, 131072 / (NUM_THREADS * CLUSTER_SIZE), 1024,
                                      int32_t, RETURN_VALUE>;

// How many clusters of the kernel fit on the device at once.
template<typename Kernel>
static int max_active_clusters() {
    static const int count = [] {
        auto kernel = topk_kernel__fp32_cluster<Kernel>;
        KU_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Kernel::DYNAMIC_SMEM_BYTES));
        cudaLaunchAttribute attribute;
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {Kernel::CLUSTER_SIZE, 1, 1};
        cudaLaunchConfig_t config {};
        config.gridDim = dim3(Kernel::CLUSTER_SIZE, 1024);
        config.blockDim = dim3(Kernel::NUM_THREADS);
        config.dynamicSmemBytes = Kernel::DYNAMIC_SMEM_BYTES;
        config.attrs = &attribute;
        config.numAttrs = 1;
        int result = 0;
        KU_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&result, (void*)kernel, &config));
        return result;
    }();
    return count;
}

// Runs the cluster kernel of Config when it serves the call and every row's cluster fits the
// first wave (a row's cluster holds the whole row on chip, so a second wave loses to the
// one-CTA-per-row kernel); returns whether it ran.
template<typename Config>
static bool try_run(const TopkSelectArgs &args) {
    using Kernel = TopkSelectKernelFP32Cluster<Config>;
    if (!Kernel::is_supported(args) || args.batch_size > (uint32_t)max_active_clusters<Kernel>()) {
        return false;
    }
    run_topk_select_kernel<Config>(args);
    return true;
}

bool try_run_topk_select_kernel(const TopkSelectArgs &args) {
    auto run = [&]<bool RETURN_VALUE>() {
        // Below 24 rows 8 CTAs of 512 threads spread a row over more SMs; from 24 rows on, 4 CTAs
        // of 1024 threads (one per SM) halve the peers in each cluster barrier and DSMEM reduction.
        if (args.batch_size < 24) {
            return try_run<Vocab128kConfig<8, 512, 2, RETURN_VALUE>>(args);
        }
        return try_run<Vocab128kConfig<4, 1024, 1, RETURN_VALUE>>(args);
    };
    return args.return_value ? run.template operator()<true>() : run.template operator()<false>();
}

}   // topk_select_fp32_cluster
