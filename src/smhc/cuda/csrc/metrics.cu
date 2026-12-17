#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include "auxiliary.h"
#include "metrics.h"
#include "point_cloud_structs.h"

namespace solution::metrics
{
namespace
{

// Each thread keeps one bit per matched threshold. Larger requests use
// consecutive batches over the same two trees, preserving the input order.
constexpr int batch_size = 32;
struct ThresholdBatch
{
    int count;
    float max_radius2;
    float radius2[batch_size];
    float cosine[batch_size];
    bool dir_signed[batch_size];
};

// Keep dot products rounded as in the CPU metric even with --use_fast_math.
__device__ float dot3(const float3& a, const float3& b)
{
    return __fadd_rn(__fadd_rn(a.x * b.x, a.y * b.y), a.z * b.z);
}

__device__ unsigned traverse_tree(
    const pc_structs::detailed* tree,
    const int points_num,
    const pc_structs::detailed& query,
    const ThresholdBatch& thresholds
)
{
    const float query_norm = __fsqrt_rn(dot3(query.direction, query.direction));
    if (query_norm == 0.f)
        return 0;

    // The balanced tree is stored in heap order with 32-bit node indices.
    struct StackEntry {
        int node;
        float plane_dist2;
    };
    StackEntry stack[32];
    int depth = 0;
    int curr = 0;
    unsigned matched = 0;
    const unsigned all = ~0u >> (batch_size - thresholds.count);
    float radius2 = thresholds.max_radius2;

    while (true)
    {
        while (curr < points_num)
        {
            const auto& node = tree[curr];
            float3 delta;
            subout(query.position, node.position, delta);
            const float dist2 = dot3(delta, delta);
            if (dist2 <= radius2)
            {
                const float denom = query_norm * __fsqrt_rn(dot3(node.direction, node.direction));
                if (denom > 0.f)
                {
                    const float dot = dot3(query.direction, node.direction);
                    const float cosine = fminf(1.f, fmaxf(-1.f, __fdiv_rn(dot, denom)));

                    // Shrink to the largest unmatched radius, without assuming
                    // any ordering of the radius/angle pairs.
                    radius2 = 0.f;
                    for (int i = 0; i < thresholds.count; ++i)
                    {
                        const unsigned bit = 1u << i;
                        if (matched & bit)
                            continue;
                        const float alignment = thresholds.dir_signed[i] ? cosine : fabsf(cosine);
                        if (dist2 <= thresholds.radius2[i] && alignment >= thresholds.cosine[i])
                            matched |= bit;
                        else
                            radius2 = fmaxf(radius2, thresholds.radius2[i]);
                    }
                    if (matched == all)
                        return matched;
                }
            }

            const float plane_dist = cukd::get_coord(delta, node.split_dim);
            const float plane_dist2 = plane_dist * plane_dist;
            if (curr >= points_num / 2)
                break;
            const int left = 2 * curr + 1;
            const int near_child = plane_dist < 0.f ? left : left + 1;
            const int far_child = plane_dist < 0.f ? left + 1 : left;
            if (far_child < points_num && plane_dist2 <= radius2)
                stack[depth++] = {far_child, plane_dist2};
            curr = near_child;
        }

        // A closer match may have reduced the radius since this branch was saved.
        do
        {
            if (depth == 0)
                return matched;
            --depth;
        } while (stack[depth].plane_dist2 > radius2);
        curr = stack[depth].node;
    }
}

__global__ void count_matches(
    const pc_structs::detailed* src,
    const int src_count,
    const pc_structs::detailed* dst,
    const int dst_count,
    const ThresholdBatch thresholds,
    int* counts
)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Even the padding lanes participate in the warp reduction.
    const unsigned matched = idx < src_count
        ? traverse_tree(dst, dst_count, src[idx], thresholds)
        : 0u;
    for (int i = 0; i < thresholds.count; ++i)
    {
        const unsigned votes = __ballot_sync(0xffffffffu, (matched & (1u << i)) != 0);
        if (threadIdx.x % warpSize == 0 && votes)
            atomicAdd(counts + i, __popc(votes));
    }
}

thrust::device_vector<pc_structs::detailed> build_tree(
    const float* positions,
    const float* directions,
    const int count,
    cukd::box_t<float3>* bounds
)
{
    std::vector<pc_structs::detailed> points;
    points.reserve(count);
    for (int i = 0; i < count; ++i)
    {
        const float3 pos = {positions[3*i], positions[3*i+1], positions[3*i+2]};
        const float3 dir = {directions[3*i], directions[3*i+1], directions[3*i+2]};
        points.emplace_back(dir, pos);
    }

    thrust::device_vector<pc_structs::detailed> tree(points.begin(), points.end());
    cukd::buildTree<pc_structs::detailed, pc_structs::detailed_traits>(tree.data().get(), count, bounds);
    CUDA_CHECK_ERRORS("KD tree construction failure");
    return tree;
}

} // namespace

int run(
    const float* position_thresholds,
    const float* direction_thresholds,
    const int thresholds_num,
    const float* gt_positions,
    const float* gt_directions,
    const int gt_particles_num,
    const float* estimated_positions,
    const float* estimated_directions,
    const int estimated_points_num,
    float* precision_scores,
    float* recall_scores,
    float* f_scores,
    const std::optional<bool> dir_signed,
    const bool verbose
)
{
    if (thresholds_num == 0)
        return 0;
    if (gt_particles_num <= 0 || estimated_points_num <= 0)
        throw std::invalid_argument("Both point clouds must be non-empty");

    thrust::device_vector<cukd::box_t<float3>> bounds(1);
    if (verbose) printf("Building KD trees for GT and estimated points...\n");
    const auto gt = build_tree(gt_positions, gt_directions, gt_particles_num, bounds.data().get());
    const auto estimated = build_tree(estimated_positions, estimated_directions, estimated_points_num, bounds.data().get());

    constexpr int threads = 128;
    // With both modes requested, the second row uses the same threshold
    // pairs but only accepts forward matches. Both rows share the trees.
    const int scores_num = dir_signed.has_value() ? thresholds_num : 2 * thresholds_num;
    thrust::device_vector<int> counts(2 * scores_num, 0);
    for (int begin = 0; begin < scores_num; begin += batch_size)
    {
        ThresholdBatch batch{};
        batch.count = std::min(batch_size, scores_num - begin);
        for (int i = 0; i < batch.count; ++i)
        {
            const int index = (begin + i) % thresholds_num;
            const bool use_sign = dir_signed.value_or(begin + i >= thresholds_num);
            const float radius = position_thresholds[index];
            const float degrees = direction_thresholds[index];
            if (!(radius >= 0.f && degrees >= 0.f))
                throw std::invalid_argument("Thresholds must be non-negative");
            batch.radius2[i] = radius * radius;
            batch.max_radius2 = std::max(batch.max_radius2, batch.radius2[i]);
            batch.dir_signed[i] = use_sign;
            batch.cosine[i] = cosf(degrees * static_cast<float>(M_PI / 180.0));
        }

        if (verbose) printf("Evaluating thresholds %d to %d on GPU...\n", begin + 1, begin + batch.count);
        // Estimated -> GT gives precision, GT -> estimated gives recall.
        count_matches<<<div_round_up(estimated_points_num, threads), threads>>>(
            estimated.data().get(), estimated_points_num, gt.data().get(), gt_particles_num,
            batch, counts.data().get() + begin);
        CUDA_CHECK_ERRORS("Precision kernel failed");
        count_matches<<<div_round_up(gt_particles_num, threads), threads>>>(
            gt.data().get(), gt_particles_num, estimated.data().get(), estimated_points_num,
            batch, counts.data().get() + scores_num + begin);
        CUDA_CHECK_ERRORS("Recall kernel failed");
    }

    const thrust::host_vector<int> results = counts;
    for (int i = 0; i < scores_num; ++i)
    {
        const float precision = 100.f * results[i] / estimated_points_num;
        const float recall = 100.f * results[scores_num + i] / gt_particles_num;
        const float precision_recall_sum = precision + recall;
        const float f_score = precision_recall_sum > 0.f
            ? 2.f * (precision * recall) / precision_recall_sum
            : 0.f;
        precision_scores[i] = precision;
        recall_scores[i] = recall;
        f_scores[i] = f_score;
        const int index = i % thresholds_num;
        if (!dir_signed.has_value() && index == 0)
            printf("%s directions\n", i == 0 ? "Unsigned" : "Signed");
        printf("for radius range: %.4f, \t angle range: %.4f, \t precision: %.4f, \t recall: %.4f, \t f_score:%.4f\n",
            position_thresholds[index], direction_thresholds[index], precision, recall, f_score);
    }

    return 0;
}

}