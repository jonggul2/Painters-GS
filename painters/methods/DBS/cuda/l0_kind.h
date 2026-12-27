#pragma once

#include "painters/cuda/n_layers.h"

namespace n_layers {
namespace {

// DBS: alpha is 0 from a distance of 1 on
struct Beta {
    using Param = float;
    const float* betas;

    __device__ Param param(uint32_t i) const { return betas[i]; }
    __device__ void filter(float3& cov, float&) const { cov.x += 0.3f; cov.z += 0.3f; }
    __device__ float radius(uint32_t) const { return 1.f; }
    __device__ float cutoff(uint32_t, float) const { return 1.f; }
    __device__ static bool alpha(const float4& co, const float2& d, float beta, float& alpha) {
        const float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
        const float sigma = -2.0f * power;
        if (power > 0.f || sigma >= 1.0f) return false;
        alpha = min(0.999f, co.w * __powf(1.0f - sigma, beta));
        return true;
    }
};

}
}
