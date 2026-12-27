#pragma once

#include "painters/cuda/n_layers.h"

namespace n_layers {
namespace {

// gsplat: alpha goes up to 0.999
struct AuGSGaussian : Gaussian {
    __device__ static bool alpha(const float4& co, const float2& d, Param, float& alpha) {
        const float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
        if (power > 0.f) return false;
        alpha = min(0.999f, co.w * expf(power));
        return alpha >= 1.f / 255.f;
    }
};

}
}
