#pragma once

#include "painters/cuda/n_layers.h"

namespace n_layers {
namespace {

struct MipGaussian : Gaussian {
    float kernel_size;

    // the 2D Mip filter of upstream's computeCov2D
    __device__ void filter(float3& cov, float& opacity) const {
        const float det_0 = max(1e-6, cov.x * cov.z - cov.y * cov.y);
        const float det_1 = max(1e-6, (cov.x + kernel_size) * (cov.z + kernel_size) - cov.y * cov.y);
        float coef = sqrt(det_0 / (det_1 + 1e-6) + 1e-6);
        if (det_0 <= 1e-6 || det_1 <= 1e-6) coef = 0.0f;
        cov.x += kernel_size;
        cov.z += kernel_size;
        opacity *= coef;
    }
};

}
}
