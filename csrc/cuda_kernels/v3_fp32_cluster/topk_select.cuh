/*
TopK select kernel, fp32 cluster variant: one thread-block cluster per row.

The fp32 kernel of `v3_fp32` runs one CTA per row, so a decode batch of 32 rows leaves most SMs
idle. This variant splits each row over a cluster of CTAs that each hold their slice of the row
in registers, and agrees on the k-th largest key through histograms reduced over distributed
shared memory.

It writes the same output as `v3_fp32` with `sorted_value == sorted_index == false`, element for
element: the same index set, the same values and the same order. That kernel's unsorted output is
the stable top-k of the row walked in its visit order (the tail first, then the 512-element
segments in the pseudo-random permutation of `TopkSelectKernelBase`), with ties at the k-th value
going to the earliest visited elements and the survivors kept in visit order. This kernel walks
the row in the same order: CTA r of the cluster owns visit positions [r * CTA_SPAN, (r+1) *
CTA_SPAN), warp w of it the next WARP_SPAN positions, and the selected elements are written at
their rank in visit order.

Steps of one row:
  1. load the slice, convert every value to an order-preserving key (-0.0 folded onto +0.0, so
     key order is float order) and take each lane's maximum key;
  2. find a filter threshold T, the floor of the 16-bit key prefix holding the k-th largest lane
     maximum (two cluster histogram passes over one key per thread); every lane maximum is a
     distinct element, so at least k elements are >= T and the k-th largest key P is >= T;
  3. find P with up to four 8-bit radix passes over the candidates (keys >= T), stopping early
     when k ends on a bucket edge;
  4. count the elements > P and == P per warp and per CTA, exchange the CTA counts, and write
     every element > P and the first (k - #(> P)) elements == P in visit order.

Usage caveats:
  - Only `vocab_size`s whose visit order tiles exactly over the cluster are served
    (`is_supported`); the caller falls back to `v3_fp32` for the rest.
  - `end`, `begin`, sorted outputs and k other than the instantiated MAX_TOPK are not supported.
*/

#pragma once

#include "topk_select.h"

#include <cutlass/kernel_launch.h>
#include <kerutils/kerutils.cuh>

#include "structs.h"
#include "cuda_kernels/utils.cuh"

// Phase markers for G-Watch's xtrace; only a tracing build defines DS_FP32_CLUSTER_XTRACE.
#ifdef DS_FP32_CLUSTER_XTRACE
#include "gwatch/cuda/trace.hpp"
#define DS_XTRACE_START(id) GWATCH_CUDA_KERNEL_SCOPE_START(id)
#define DS_XTRACE_END(id) GWATCH_CUDA_KERNEL_SCOPE_END(id)
#else
#define DS_XTRACE_START(id)
#define DS_XTRACE_END(id)
#endif

namespace topk_select_fp32_cluster {

// The visit order of `TopkSelectKernelBase` (common_parts.cuh); both must change together.
static constexpr uint32_t NUM_ELEMS_PER_SEG = 512;
static constexpr uint32_t NUM_TAIL_ELEMS = 4096;
static constexpr uint32_t NUM_TAIL_SEGS = NUM_TAIL_ELEMS / NUM_ELEMS_PER_SEG;
static constexpr uint32_t NUM_SEGS_IN_INIT_WINDOW = 8192 / NUM_ELEMS_PER_SEG;
static constexpr uint32_t PERM_ADD_BASE = 0x22262226u;
static constexpr uint32_t PERM_MUL_PRIME = 0xB559EB75u;

static constexpr uint32_t NEG_INF_BITS = 0xFF800000u;
static constexpr uint32_t NUM_BUCKETS = 256;

// Visit-order geometry of a row of `vocab_size` elements, as `v3_fp32` computes it.
struct VisitOrder {
    uint32_t num_perm_segs;
    uint32_t num_perm_elems;
    uint32_t perm_mul;
    uint32_t num_positions;     // tail (padded to NUM_TAIL_ELEMS) plus the permuted segments

    __host__ __device__ static VisitOrder of(uint32_t vocab_size) {
        uint32_t num_input_segs = (vocab_size + NUM_ELEMS_PER_SEG - 1) / NUM_ELEMS_PER_SEG;
        uint32_t num_perm_segs = num_input_segs <= NUM_SEGS_IN_INIT_WINDOW
            ? 0u : (num_input_segs - 1) / NUM_TAIL_SEGS * NUM_TAIL_SEGS;
        uint32_t perm_len = num_perm_segs > 1 ? num_perm_segs : 1u;
        return {num_perm_segs, num_perm_segs * NUM_ELEMS_PER_SEG, PERM_MUL_PRIME % perm_len,
                NUM_TAIL_ELEMS + num_perm_segs * NUM_ELEMS_PER_SEG};
    }

    // Index of the element at visit position `pos`; tail positions past the row are the -inf
    // placeholders `v3_fp32` pads its tail with, and keep the index it gives them.
    __device__ __forceinline__ uint32_t index_at(uint32_t pos) const {
        if (pos < NUM_TAIL_ELEMS) {
            return num_perm_elems + pos;
        }
        uint32_t seg = (pos - NUM_TAIL_ELEMS) / NUM_ELEMS_PER_SEG;
        uint32_t perm_seg = (seg * perm_mul + PERM_ADD_BASE) % num_perm_segs;
        return perm_seg * NUM_ELEMS_PER_SEG + pos % NUM_ELEMS_PER_SEG;
    }
};

// Order-preserving key of an fp32 value; -0.0 maps onto +0.0 so that key equality is float
// equality, which is what `v3_fp32` compares with.
__device__ __forceinline__ uint32_t to_key(uint32_t bits) {
    bits = bits == 0x80000000u ? 0u : bits;
    return bits ^ ((uint32_t)((int32_t)bits >> 31) | 0x80000000u);
}

__device__ __forceinline__ uint32_t from_key(uint32_t key) {
    return key & 0x80000000u ? key ^ 0x80000000u : ~key;
}

__device__ __forceinline__ uint32_t cluster_ctarank() {
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    return rank;
}

__device__ __forceinline__ void cluster_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_sync() {
    cluster_arrive();
    cluster_wait();
}

// Load a uint32 from the shared memory of CTA `rank` of the cluster, at the offset `ptr` has in ours.
__device__ __forceinline__ uint32_t ld_shared_cluster(const uint32_t *ptr, uint32_t rank) {
    uint32_t local = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint32_t remote, value;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(rank));
    asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(value) : "r"(remote) : "memory");
    return value;
}

template<uint32_t CLUSTER_SIZE_, uint32_t NUM_THREADS_, uint32_t TARGET_OCCUPANCY_, uint32_t NUM_ELEMS_PER_THREAD_,
         uint32_t MAX_TOPK_, typename OutIdxT_, bool RETURN_VALUE_>
struct ClusterConfig {
    static constexpr uint32_t CLUSTER_SIZE = CLUSTER_SIZE_;
    static constexpr uint32_t NUM_THREADS = NUM_THREADS_;
    static constexpr uint32_t TARGET_OCCUPANCY = TARGET_OCCUPANCY_;    // CTAs per SM
    static constexpr uint32_t NUM_ELEMS_PER_THREAD = NUM_ELEMS_PER_THREAD_;
    static constexpr uint32_t MAX_TOPK = MAX_TOPK_;
    using OutIdxT = OutIdxT_;
    static constexpr bool RETURN_VALUE = RETURN_VALUE_;
};

template<typename Config>
class TopkSelectKernelFP32Cluster {
public:
    using OutIdxT = typename Config::OutIdxT;
    static constexpr uint32_t CLUSTER_SIZE = Config::CLUSTER_SIZE;
    static constexpr uint32_t NUM_THREADS = Config::NUM_THREADS;
    static constexpr uint32_t TARGET_OCCUPANCY = Config::TARGET_OCCUPANCY;
    static constexpr uint32_t NUM_WARPS = NUM_THREADS / 32;
    static constexpr uint32_t MAX_TOPK = Config::MAX_TOPK;
    static constexpr uint32_t NUM_ELEMS_PER_THREAD = Config::NUM_ELEMS_PER_THREAD;
    static constexpr uint32_t NUM_ELEMS_PER_LOAD = 8;  // one 32-byte load
    static constexpr uint32_t NUM_LOADS = NUM_ELEMS_PER_THREAD / NUM_ELEMS_PER_LOAD;
    static constexpr uint32_t NUM_ELEMS_PER_WARP_LOAD = 32 * NUM_ELEMS_PER_LOAD;
    static constexpr uint32_t WARP_SPAN = 32 * NUM_ELEMS_PER_THREAD;
    static constexpr uint32_t CTA_SPAN = NUM_WARPS * WARP_SPAN;
    static constexpr uint32_t ROW_SPAN = CLUSTER_SIZE * CTA_SPAN;
    static_assert(NUM_ELEMS_PER_THREAD % NUM_ELEMS_PER_LOAD == 0);
    static_assert(NUM_ELEMS_PER_SEG % NUM_ELEMS_PER_WARP_LOAD == 0, "a warp load must stay inside one segment");
    static_assert(NUM_THREADS * CLUSTER_SIZE >= MAX_TOPK, "the lane maxima must number at least k");
    static_assert(NUM_WARPS <= 32 && CLUSTER_SIZE <= 32);
    static_assert(NUM_THREADS >= NUM_BUCKETS);

    struct SharedMemory {
        uint32_t histogram[2][NUM_BUCKETS];     // read by the other CTAs of the cluster
        CUTE_ALIGNAS(16) uint32_t total[NUM_BUCKETS];
        uint32_t cta_threshold;                 // read by the other CTAs of the cluster
        uint32_t warp_gt[NUM_WARPS];
        uint32_t warp_eq[NUM_WARPS];
        uint32_t cta_counts[3];                 // #(> P), #(== P), NaN seen; read by the other CTAs
        uint32_t peer_counts[3][CLUSTER_SIZE];
        uint32_t pivot_bucket;
        uint32_t pivot_need;
        uint32_t pivot_whole;
    };

    // Dynamic shared memory holds each warp's keys, WARP_SPAN of them per warp; load l of a warp
    // fills slots [l * 256, (l + 1) * 256) of its region as [half][lane] uint4, so a warp's 16-byte
    // accesses are contiguous. Once the threshold is known each warp compacts its candidates in
    // place to the front of its region, with their warp-relative visit positions beside them.
    static constexpr size_t KEY_BUFFER_BYTES = (size_t)NUM_ELEMS_PER_THREAD * NUM_THREADS * sizeof(uint32_t);
    static constexpr size_t POS_BUFFER_BYTES = (size_t)NUM_ELEMS_PER_THREAD * NUM_THREADS * sizeof(uint16_t);
    static constexpr size_t DYNAMIC_SMEM_BYTES = KEY_BUFFER_BYTES + POS_BUFFER_BYTES;
    static_assert(WARP_SPAN <= 65536, "warp-relative positions are 16-bit");

    static __device__ __forceinline__ uint4 *key_slot(uint32_t *warp_keys, uint32_t l, uint32_t half, uint32_t lane_idx) {
        return reinterpret_cast<uint4*>(warp_keys + l * NUM_ELEMS_PER_WARP_LOAD + half * (NUM_ELEMS_PER_WARP_LOAD / 2)) + lane_idx;
    }

    static __device__ __forceinline__ void store_keys(uint32_t *warp_keys, uint32_t l, uint32_t lane_idx, const uint32_t (&keys)[NUM_ELEMS_PER_LOAD]) {
        *key_slot(warp_keys, l, 0, lane_idx) = make_uint4(keys[0], keys[1], keys[2], keys[3]);
        *key_slot(warp_keys, l, 1, lane_idx) = make_uint4(keys[4], keys[5], keys[6], keys[7]);
    }

    static __device__ __forceinline__ void load_keys(uint32_t *warp_keys, uint32_t l, uint32_t lane_idx, uint32_t (&keys)[NUM_ELEMS_PER_LOAD]) {
        uint4 lo = *key_slot(warp_keys, l, 0, lane_idx), hi = *key_slot(warp_keys, l, 1, lane_idx);
        keys[0] = lo.x; keys[1] = lo.y; keys[2] = lo.z; keys[3] = lo.w;
        keys[4] = hi.x; keys[5] = hi.y; keys[6] = hi.z; keys[7] = hi.w;
    }

    static bool is_supported(const TopkSelectArgs &args) {
        VisitOrder order = VisitOrder::of(args.vocab_size);
        return order.num_perm_segs != 0 && order.num_positions == ROW_SPAN && args.vocab_size % NUM_ELEMS_PER_LOAD == 0
            && args.topk == MAX_TOPK && args.begin_ptr == nullptr && args.end_ptr == nullptr
            && !args.sorted_value && !args.sorted_index && args.return_value == Config::RETURN_VALUE
            && args.stride_input_batch % NUM_ELEMS_PER_LOAD == 0;
    }

    // Warp 0 finds the bucket holding the `need`-th largest key of `smem.total`, how many keys of
    // that bucket are still needed, and whether that is the whole bucket.
    static __device__ __forceinline__ void find_pivot_bucket(SharedMemory &smem, uint32_t need, uint32_t lane_idx) {
        uint32_t counts[8];
        *reinterpret_cast<uint4*>(counts) = *reinterpret_cast<const uint4*>(smem.total + lane_idx * 8);
        *reinterpret_cast<uint4*>(counts + 4) = *reinterpret_cast<const uint4*>(smem.total + lane_idx * 8 + 4);
        find_pivot_bucket_in(smem, counts, need, lane_idx);
    }

    static __device__ __forceinline__ void find_pivot_bucket_in(SharedMemory &smem, const uint32_t (&counts)[8], uint32_t need, uint32_t lane_idx) {
        uint32_t lane_sum = 0;
        CUTE_UNROLL
        for (uint32_t j = 0; j < 8; ++j) {
            lane_sum += counts[j];
        }
        uint32_t above = warp_level_exclusive_suffix_sum(lane_sum, lane_idx);
        CUTE_UNROLL
        for (int32_t j = 7; j >= 0; --j) {
            uint32_t with_bucket = above + counts[j];
            if (above < need && need <= with_bucket) {
                smem.pivot_bucket = lane_idx * 8 + j;
                smem.pivot_need = need - above;
                smem.pivot_whole = need == with_bucket;
            }
            above = with_bucket;
        }
    }

    // One histogram pass over the cluster: every thread adds the buckets `for_each_item` hands it
    // to its CTA's histogram, the histograms are summed over the cluster and the pivot bucket of
    // the `need`-th largest key is broadcast through shared memory.
    template<typename ForEachItem>
    static __device__ __forceinline__ void cluster_histogram_pass(
        SharedMemory &smem, uint32_t pass_idx, uint32_t need, uint32_t warp_idx, uint32_t lane_idx,
        const ForEachItem &for_each_item
    ) {
        uint32_t *histogram = smem.histogram[pass_idx & 1];
        uint32_t histogram_base = static_cast<uint32_t>(__cvta_generic_to_shared(histogram));
        for_each_item([&](uint32_t bucket) {
            uint32_t addr;
            asm volatile("mad.lo.u32 %0, %1, 4, %2; red.shared.add.u32 [%0], 1;"
                         : "=r"(addr) : "r"(bucket), "r"(histogram_base) : "memory");
        });
        // The barrier publishes every histogram of this pass; it also tells us that every CTA has
        // finished reading the previous pass's histograms, so the other buffer may be cleared.
        cluster_sync();
        if (threadIdx.x < NUM_BUCKETS) {
            uint32_t sum = 0;
            CUTE_UNROLL
            for (uint32_t rank = 0; rank < CLUSTER_SIZE; ++rank) {
                sum += ld_shared_cluster(histogram + threadIdx.x, rank);
            }
            smem.total[threadIdx.x] = sum;
            smem.histogram[(pass_idx & 1) ^ 1][threadIdx.x] = 0;
        }
        __syncthreads();
        if (warp_idx == 0) {
            find_pivot_bucket(smem, need, lane_idx);
        }
        __syncthreads();
    }

    // A histogram pass over this CTA alone: `smem.total` must be zero on entry and is zero again on
    // exit; the pivot bucket of the `need`-th largest key is broadcast through shared memory.
    template<typename ForEachItem>
    static __device__ __forceinline__ void cta_histogram_pass(
        SharedMemory &smem, uint32_t need, uint32_t warp_idx, uint32_t lane_idx, const ForEachItem &for_each_item
    ) {
        uint32_t histogram_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.total));
        for_each_item([&](uint32_t bucket) {
            uint32_t addr;
            asm volatile("mad.lo.u32 %0, %1, 4, %2; red.shared.add.u32 [%0], 1;"
                         : "=r"(addr) : "r"(bucket), "r"(histogram_base) : "memory");
        });
        __syncthreads();
        if (warp_idx == 0) {
            find_pivot_bucket(smem, need, lane_idx);
        }
        __syncthreads();
        if (threadIdx.x < NUM_BUCKETS) {
            smem.total[threadIdx.x] = 0;
        }
    }

    static __device__ __forceinline__ void topk_select_kernel_devfunc(const TopkSelectArgs &args) {
        __shared__ SharedMemory smem;
        extern __shared__ uint4 dynamic_smem[];
        uint32_t *warp_keys = reinterpret_cast<uint32_t*>(dynamic_smem) + (threadIdx.x / 32) * WARP_SPAN;
        uint16_t *warp_pos = reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(dynamic_smem) + KEY_BUFFER_BYTES) + (threadIdx.x / 32) * WARP_SPAN;

        const uint32_t rank = cluster_ctarank();
        const uint32_t batch_idx = blockIdx.y;
        const uint32_t warp_idx = threadIdx.x / 32;
        const uint32_t lane_idx = threadIdx.x % 32;
        const uint32_t topk = MAX_TOPK;
        const VisitOrder order = VisitOrder::of(args.vocab_size);
        const float *input_row = static_cast<const float*>(args.input) + (uint64_t)batch_idx * args.stride_input_batch;

        if (threadIdx.x < NUM_BUCKETS) {
            smem.histogram[0][threadIdx.x] = 0;
            smem.histogram[1][threadIdx.x] = 0;
            smem.total[threadIdx.x] = 0;
        }

        DS_XTRACE_START(1);
        // 1. Load. Element (load l, lane, e) of warp w sits at visit position
        //    warp_base + l * NUM_ELEMS_PER_WARP_LOAD + lane * NUM_ELEMS_PER_LOAD + e.
        //    Its key goes to shared memory; the passes below loop over it without unrolling, so
        //    the kernel's code stays small enough to fetch quickly on every launch.
        const uint32_t warp_base = rank * CTA_SPAN + warp_idx * WARP_SPAN;
        bool have_nan = false;
        uint32_t lane_max = 0;
        CUTE_UNROLL
        for (uint32_t l = 0; l < NUM_LOADS; ++l) {
            uint32_t pos = warp_base + l * NUM_ELEMS_PER_WARP_LOAD + lane_idx * NUM_ELEMS_PER_LOAD;
            uint32_t index = order.index_at(pos);
            uint32_t bits[NUM_ELEMS_PER_LOAD];
            if (index < args.vocab_size) {
                KU_LDG_256(input_row + index, bits, ".nc", "no_allocate", "evict_first", "256B");
            } else {
                CUTE_UNROLL
                for (uint32_t e = 0; e < NUM_ELEMS_PER_LOAD; ++e) {
                    bits[e] = NEG_INF_BITS;
                }
            }
            uint32_t keys[NUM_ELEMS_PER_LOAD];
            CUTE_UNROLL
            for (uint32_t e = 0; e < NUM_ELEMS_PER_LOAD; ++e) {
                have_nan |= (bits[e] & 0x7FFFFFFFu) > 0x7F800000u;
                keys[e] = to_key(bits[e]);
                lane_max = max(lane_max, keys[e]);
            }
            store_keys(warp_keys, l, lane_idx, keys);
        }
        __syncthreads();    // histograms cleared
        DS_XTRACE_END(1);
        DS_XTRACE_START(2);

        // 2. Filter threshold from the lane maxima. Each CTA takes t, the floor of the 16-bit
        //    prefix holding the ceil(k / CLUSTER_SIZE)-th largest of its own lane maxima, and the
        //    cluster takes the minimum: every CTA has that many lane maxima >= its t, each a
        //    distinct element, so at least k elements are >= the threshold and so is the k-th
        //    largest key P.
        const uint32_t cta_need = (topk + CLUSTER_SIZE - 1) / CLUSTER_SIZE;
        cta_histogram_pass(smem, cta_need, warp_idx, lane_idx, [&](const auto &add) {
            add(lane_max >> 24);
        });
        const uint32_t cta_threshold_hi = smem.pivot_bucket;
        const uint32_t cta_need_lo = smem.pivot_need;
        __syncthreads();    // `smem.total` cleared
        cta_histogram_pass(smem, cta_need_lo, warp_idx, lane_idx, [&](const auto &add) {
            if ((lane_max >> 24) == cta_threshold_hi) {
                add((lane_max >> 16) & 0xFFu);
            }
        });
        if (threadIdx.x == 0) {
            smem.cta_threshold = (cta_threshold_hi << 24) | (smem.pivot_bucket << 16);
        }
        cluster_sync();
        uint32_t threshold = ld_shared_cluster(&smem.cta_threshold, lane_idx % CLUSTER_SIZE);
        CUTE_UNROLL
        for (uint32_t offset = CLUSTER_SIZE / 2; offset > 0; offset /= 2) {
            threshold = min(threshold, __shfl_xor_sync(0xFFFFFFFFu, threshold, offset));
        }
        uint32_t pass_idx = 0;
        uint32_t need = topk;
        DS_XTRACE_END(2);
        DS_XTRACE_START(7);

        // Compact this warp's keys >= threshold, in visit order, to the front of its region. A write
        // never passes the slots this warp has read: after load l at most (l + 1) * 256 keys are
        // written, all into slots of loads <= l.
        const uint32_t lanes_below = (1u << lane_idx) - 1u;
        uint32_t num_candidates = 0;
        #pragma unroll 1
        for (uint32_t l = 0; l < NUM_LOADS; ++l) {
            uint32_t keys[NUM_ELEMS_PER_LOAD];
            load_keys(warp_keys, l, lane_idx, keys);
            __syncwarp();
            uint32_t slot = num_candidates;
            CUTE_UNROLL
            for (uint32_t e = 0; e < NUM_ELEMS_PER_LOAD; ++e) {
                uint32_t ballot = __ballot_sync(0xFFFFFFFFu, keys[e] >= threshold);
                slot += __popc(ballot & lanes_below);
                num_candidates += __popc(ballot);
            }
            CUTE_UNROLL
            for (uint32_t e = 0; e < NUM_ELEMS_PER_LOAD; ++e) {
                if (keys[e] >= threshold) {
                    warp_keys[slot] = keys[e];
                    warp_pos[slot] = l * NUM_ELEMS_PER_WARP_LOAD + lane_idx * NUM_ELEMS_PER_LOAD + e;
                    ++slot;
                }
            }
            __syncwarp();
        }
        DS_XTRACE_END(7);
        DS_XTRACE_START(3);
        // 3. The k-th largest key P, by radix passes over the candidates (keys >= threshold).
        //    Candidates of real logits span a few octaves above the threshold, so the first pass
        //    buckets their top 16 bits relative to the threshold's: 255 steps, all larger keys in
        //    the last bucket. When P's 16-bit prefix lands below that bucket one pass settles 16
        //    bits; otherwise the passes start over from bit 31.
        const uint32_t base_prefix = threshold >> 16;
        cluster_histogram_pass(smem, pass_idx++, topk, warp_idx, lane_idx, [&](const auto &add) {
            for (uint32_t i = lane_idx; i < num_candidates; i += 32) {
                add(min((warp_keys[i] >> 16) - base_prefix, NUM_BUCKETS - 1));
            }
        });
        uint32_t prefix = 0;
        uint32_t resolved_bits = 0;
        uint32_t pivot = 0;
        bool found = false;
        need = topk;
        if (smem.pivot_bucket < NUM_BUCKETS - 1) {
            prefix = base_prefix + smem.pivot_bucket;
            resolved_bits = 16;
            need = smem.pivot_need;
            // All keys of the bucket are taken, so its floor serves as P: the elements > P
            // and == P are exactly the k largest.
            found = smem.pivot_whole;
            pivot = prefix << 16;
        }
        #pragma unroll 1
        while (!found) {
            const uint32_t shift = 24 - resolved_bits;
            const uint32_t prefix_shift = 32 - resolved_bits;
            cluster_histogram_pass(smem, pass_idx++, need, warp_idx, lane_idx, [&](const auto &add) {
                for (uint32_t i = lane_idx; i < num_candidates; i += 32) {
                    uint32_t key = warp_keys[i];
                    if (resolved_bits == 0 || (key >> prefix_shift) == prefix) {
                        add((key >> shift) & 0xFFu);
                    }
                }
            });
            prefix = (prefix << 8) | smem.pivot_bucket;
            resolved_bits += 8;
            need = smem.pivot_need;
            found = smem.pivot_whole || resolved_bits == 32;
            pivot = prefix << (32 - resolved_bits);
        }

        DS_XTRACE_END(3);
        DS_XTRACE_START(4);
        // 4. Count, exchange and write. Selected elements are those > P and the first
        //    (k - #(> P)) elements == P in visit order; each goes to its rank in visit order.
        // Every element >= P is a candidate (P >= threshold), so the candidate lists hold all of them.
        uint32_t warp_gt = 0, warp_eq = 0;
        for (uint32_t i = lane_idx; i < num_candidates; i += 32) {
            uint32_t key = warp_keys[i];
            warp_gt += key > pivot;
            warp_eq += key == pivot;
        }
        warp_gt = __reduce_add_sync(0xFFFFFFFFu, warp_gt);
        warp_eq = __reduce_add_sync(0xFFFFFFFFu, warp_eq);
        if (lane_idx == 0) {
            smem.warp_gt[warp_idx] = warp_gt;
            smem.warp_eq[warp_idx] = warp_eq;
        }
        have_nan = __syncthreads_or(have_nan);
        uint32_t stored_gt = lane_idx < NUM_WARPS ? smem.warp_gt[lane_idx] : 0u;
        uint32_t stored_eq = lane_idx < NUM_WARPS ? smem.warp_eq[lane_idx] : 0u;
        uint32_t warp_gt_before = __reduce_add_sync(0xFFFFFFFFu, lane_idx < warp_idx ? stored_gt : 0u);
        uint32_t warp_eq_before = __reduce_add_sync(0xFFFFFFFFu, lane_idx < warp_idx ? stored_eq : 0u);
        if (warp_idx == 0) {
            uint32_t cta_gt = __reduce_add_sync(0xFFFFFFFFu, stored_gt);
            uint32_t cta_eq = __reduce_add_sync(0xFFFFFFFFu, stored_eq);
            if (lane_idx == 0) {
                smem.cta_counts[0] = cta_gt;
                smem.cta_counts[1] = cta_eq;
                smem.cta_counts[2] = have_nan;
            }
        }
        cluster_sync();
        if (threadIdx.x < 3 * CLUSTER_SIZE) {
            uint32_t which = threadIdx.x / CLUSTER_SIZE, peer = threadIdx.x % CLUSTER_SIZE;
            smem.peer_counts[which][peer] = ld_shared_cluster(smem.cta_counts + which, peer);
        }
        __syncthreads();
        // Nobody reads our shared memory after this point; the matching wait comes before exit.
        cluster_arrive();

        uint32_t gt_before = warp_gt_before, eq_before = warp_eq_before, total_gt = 0;
        bool row_has_nan = false;
        CUTE_UNROLL
        for (uint32_t peer = 0; peer < CLUSTER_SIZE; ++peer) {
            uint32_t peer_gt = smem.peer_counts[0][peer];
            total_gt += peer_gt;
            gt_before += peer < rank ? peer_gt : 0u;
            eq_before += peer < rank ? smem.peer_counts[1][peer] : 0u;
            row_has_nan |= smem.peer_counts[2][peer] != 0;
        }

        if (row_has_nan) {
            if (rank == 0) {
                if (args.abort_when_nan_found) {
                    if (threadIdx.x == 0) {
                        printf("[topk_select] NaN detected. Calling `trap;` which will result in \"unspecified launch failure\"\n");
                    }
                    __syncthreads();
                    ku::trap();
                } else if (threadIdx.x == 0) {
                    *((OutIdxT*)args.output_index + (uint64_t)batch_idx * args.stride_output_index_batch) = 0x3F3F3F3F;
                }
            }
            cluster_wait();
            return;
        }

        DS_XTRACE_END(4);
        DS_XTRACE_START(5);
        const uint32_t eq_quota = topk - total_gt;
        OutIdxT *output_index = (OutIdxT*)args.output_index + (uint64_t)batch_idx * args.stride_output_index_batch;
        float *output_value = Config::RETURN_VALUE ? (float*)args.output_value + (uint64_t)batch_idx * args.stride_output_value_batch : nullptr;
        const int32_t output_idx_offset = args.output_idx_offset != nullptr ? __ldg(args.output_idx_offset + batch_idx) : 0;
        for (uint32_t base = 0; base < num_candidates; base += 32) {
            uint32_t i = base + lane_idx;
            uint32_t key = i < num_candidates ? warp_keys[i] : 0u;
            bool is_gt = i < num_candidates && key > pivot;
            bool is_eq = i < num_candidates && key == pivot;
            uint32_t ballot_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
            uint32_t ballot_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
            uint32_t my_gt = gt_before + __popc(ballot_gt & lanes_below);
            uint32_t my_eq = eq_before + __popc(ballot_eq & lanes_below);
            gt_before += __popc(ballot_gt);
            eq_before += __popc(ballot_eq);
            if (is_gt || (is_eq && my_eq < eq_quota)) {
                uint32_t out_pos = my_gt + min(my_eq, eq_quota);
                uint32_t index = order.index_at(warp_base + warp_pos[i]);
                output_index[out_pos] = (OutIdxT)((int32_t)index + output_idx_offset);
                if constexpr (Config::RETURN_VALUE) {
                    // The key folds -0.0 onto +0.0, so zeros are read back for their sign.
                    uint32_t bits = from_key(key);
                    if (key == 0x80000000u && index < args.vocab_size) {
                        bits = __float_as_uint(input_row[index]);
                    }
                    output_value[out_pos] = __uint_as_float(bits);
                }
            }
        }
        DS_XTRACE_END(5);
        DS_XTRACE_START(6);
        cluster_wait();
        DS_XTRACE_END(6);
    }
};

template<typename Kernel>
__launch_bounds__(Kernel::NUM_THREADS, Kernel::TARGET_OCCUPANCY)
__global__ void topk_kernel__fp32_cluster(__grid_constant__ const TopkSelectArgs args) {
    Kernel::topk_select_kernel_devfunc(args);
}

template<typename Config>
void run_topk_select_kernel(const TopkSelectArgs &args) {
    using Kernel = TopkSelectKernelFP32Cluster<Config>;
    KU_ASSERT(Kernel::is_supported(args), "Dispatch failure");
    auto kernel = topk_kernel__fp32_cluster<Kernel>;
    if constexpr (Kernel::CLUSTER_SIZE > 8) {
        KU_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    }
    constexpr size_t smem_size = Kernel::DYNAMIC_SMEM_BYTES;
    KU_ASSERT(smem_size * Kernel::TARGET_OCCUPANCY <= args.shared_memory_size_per_sm);
    KU_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    ku::launch_kernel(ku::KernelLaunchConfig {
        dim3(Kernel::CLUSTER_SIZE, args.batch_size),
        dim3(Kernel::NUM_THREADS),
        smem_size,
        args.stream,
        dim3(Kernel::CLUSTER_SIZE, 1, 1)
    }, kernel, args);
}

}   // topk_select_fp32_cluster
