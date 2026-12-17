#ifndef METRICS_H_INCLUDED
#define METRICS_H_INCLUDED

#include <optional>

namespace solution
{
    namespace metrics
    {

        // Positions and radii use the same units. Direction thresholds are in degrees.
        // With nullopt, each output holds unsigned scores followed by signed scores.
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
            const bool verbose=false
        );

    }
}

#endif