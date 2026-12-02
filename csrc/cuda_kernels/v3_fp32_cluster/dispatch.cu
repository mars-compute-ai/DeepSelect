#include "topk_select.cuh"

namespace topk_select_fp32_cluster {

// Variants for vocab sizes whose visit order spans 131072 positions (DeepSeek-V4's 129280 among
// them). Each row takes one cluster of CLUSTER_SIZE CTAs.
template<uint32_t CLUSTER_SIZE, bool RETURN_VALUE>
using Vocab128kConfig = ClusterConfig<CLUSTER_SIZE, 512, 2, 131072 / (512 * CLUSTER_SIZE), 1024, int32_t, RETURN_VALUE>;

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

bool try_run_topk_select_kernel(const TopkSelectArgs &args) {
    auto run = [&]<bool RETURN_VALUE>() {
        using Config = Vocab128kConfig<8, RETURN_VALUE>;
        using Kernel = TopkSelectKernelFP32Cluster<Config>;
        // A row's cluster holds the whole row on chip, so the kernel only pays while every row's
        // cluster runs in the first wave; larger batches keep the one-CTA-per-row kernel.
        if (!Kernel::is_supported(args) || args.batch_size > (uint32_t)max_active_clusters<Kernel>()) {
            return false;
        }
        run_topk_select_kernel<Config>(args);
        return true;
    };
    return args.return_value ? run.template operator()<true>() : run.template operator()<false>();
}

}   // topk_select_fp32_cluster
