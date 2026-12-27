#pragma once

#include "painters/cuda/n_layers.h"
#include "tiles_t.h"

namespace n_layers {
namespace {

struct StudentT {
    using Param = float2;
    const float *nu, *negative;

    __device__ Param param(uint32_t i) const { return {nu[i], negative[i]}; }
    __device__ void filter(float3&, float&) const {}
    __device__ float radius(uint32_t i) const { return studentRadius(nu[i]); }
    __device__ float cutoff(uint32_t i, float opacity) const { return studentCutoff(nu[i], negative[i], opacity); }
    __device__ static bool alpha(const float4& co, const float2& d, Param p, float& alpha) {
        if (p.x < 1.f) return false;
        const float qbase = (co.x * d.x * d.x + co.z * d.y * d.y) + 2.f * co.y * d.x * d.y;
        if (qbase <= 0.f) return false;
        const float pdf = powf(1.0f + (1.0f / p.x) * qbase, -(p.x + 2.0f) / 2.0f);
        alpha = min(0.99f, max(-0.99f, co.w * pdf * p.y));
        return alpha <= -1.0f / 255.0f || alpha >= 1.0f / 255.0f;
    }
};

}
}
