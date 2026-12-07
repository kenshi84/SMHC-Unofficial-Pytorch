#ifndef HAIR_MODELS_H_INCLUDED
#define HAIR_MODELS_H_INCLUDED

#include <cstddef>
#include <cstdint>
#include <string>
#include <functional>

namespace solution
{
    namespace hair_models
    {
        int load_dot_hair_model_file(
            const std::string& model_file,
            const float positions_scale,
            std::function<float* (size_t)> positions_buffer,
            std::function<std::int32_t* (size_t)> points_per_strand_buffer
        );

        int load_dot_bin_model_file(
            const std::string& model_file,
            const float positions_scale,
            std::function<float* (size_t)> positions_buffer,
            std::function<std::int32_t* (size_t)> points_per_strand_buffer
        );

        void save_dot_bin_model_file(
            const std::string& model_file,
            const float* positions_buffer,
            std::size_t num_points,
            const std::int32_t* points_per_strand_buffer,
            std::size_t num_strands,
            const float positions_scale
        );
    }
}

#endif