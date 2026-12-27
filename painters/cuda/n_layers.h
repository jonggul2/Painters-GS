#pragma once

// Eval render of an optional layer 0 (L0) of splats under N Scaffold-type layers.
// The kinds of L0 that are not 3DGS are in cuda/l0_kind.h of their methods.

#include <cub/device/device_radix_sort.cuh>  // before NUM_CHANNELS, a macro of config.h that cub uses as a name
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include "painters/cuda/n_layers_workspace.h"
#include "painters/cuda/tiles.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>

#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace n_layers {
namespace {

constexpr int kMaxLayers = 16;
constexpr int kEmitBlock = 128;
constexpr unsigned kFullMask = 0xffffffffu;

struct Camera {
    const float *view, *proj, *center;
    int W, H;
    float focal_x, focal_y, tan_fovx, tan_fovy;
    dim3 grid;
};

struct Mlp {
    const float *w1, *b1, *w2, *b2;
};

struct Layer {
    const float *anchor, *feat, *offsets, *scaling, *rotation;
    Mlp opacity, color, cov;
    uint32_t first;  // place of its first anchor among those of all layers
    int feat_dim, hidden, color_activation;
};

struct Layers {
    Layer layer[kMaxLayers];
    int count, n_offsets;
    uint32_t anchors;
    float sigmoid_scale;

    __device__ int of(uint32_t anchor) const {
        int l = 0;
        while (l + 1 < count && anchor >= layer[l + 1].first) ++l;
        return l;
    }
};

struct Counts {
    uint32_t anchors, splats, entries;  // visible anchors, drawn splats, (tile, splat) pairs
};

// one slot for every splat of L0, then n_offsets for every visible anchor
struct Slots {
    float2* xy;
    float* depth;
    float4* conic;
    float* rgb;
    uint32_t* tiles;
};

struct Splat {
    float2 xy;
    float depth;
    float4 conic;
    uint32_t tiles;
};

// The splat of 3DGS and of every Scaffold-type layer. An L0 that differs has the same members.
struct Gaussian {
    struct Param {};

    __device__ Param param(uint32_t) const { return {}; }
    __device__ void filter(float3& cov, float&) const { cov.x += 0.3f; cov.z += 0.3f; }
    __device__ float radius(uint32_t) const { return 3.f; }
    __device__ float cutoff(uint32_t, float opacity) const { return alphaCutoff(opacity); }
    __device__ static bool alpha(const float4& co, const float2& d, Param, float& alpha) {
        const float power = -0.5f * (co.x * d.x * d.x + co.z * d.y * d.y) - co.y * d.x * d.y;
        if (power > 0.f) return false;
        alpha = min(0.99f, co.w * expf(power));
        return alpha >= 1.f / 255.f;
    }
};

__device__ __forceinline__ float3 computeCov2D(
    const Camera& cam, const float3& mean, const glm::vec3& scale, const glm::vec4& rot) {
    glm::mat3 S(1.0f);
    S[0][0] = scale.x;
    S[1][1] = scale.y;
    S[2][2] = scale.z;
    const float r = rot.x, x = rot.y, y = rot.z, z = rot.w;
    glm::mat3 R(
        1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
        2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
        2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y));
    glm::mat3 M = S * R;
    glm::mat3 V = glm::transpose(M) * M;

    float3 t = transformPoint4x3(mean, cam.view);
    const float limx = 1.3f * cam.tan_fovx, limy = 1.3f * cam.tan_fovy;
    t.x = min(limx, max(-limx, t.x / t.z)) * t.z;
    t.y = min(limy, max(-limy, t.y / t.z)) * t.z;
    glm::mat3 J(
        cam.focal_x / t.z, 0.0f, -(cam.focal_x * t.x) / (t.z * t.z),
        0.0f, cam.focal_y / t.z, -(cam.focal_y * t.y) / (t.z * t.z),
        0, 0, 0);
    glm::mat3 W(
        cam.view[0], cam.view[4], cam.view[8],
        cam.view[1], cam.view[5], cam.view[9],
        cam.view[2], cam.view[6], cam.view[10]);
    glm::mat3 T = W * J;
    glm::mat3 cov = glm::transpose(T) * V * T;
    return {cov[0][0], cov[0][1], cov[1][1]};
}

// everything of a splat but its tiles; false when it is outside the image
template <class Kind>
__device__ __forceinline__ bool project(
    const Camera& cam, const Kind& kind, uint32_t id,
    const float3& p, const glm::vec3& scale, const glm::vec4& rot, float opacity, Splat& s) {
    // a NaN or Inf center would index outside the tiles
    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z)) return false;
    s.depth = transformPoint4x3(p, cam.view).z;
    if (s.depth <= 0.2f) return false;
    float3 cov = computeCov2D(cam, p, scale, rot);
    kind.filter(cov, opacity);
    const float det = cov.x * cov.z - cov.y * cov.y;
    if (det == 0.0f) return false;
    const float invdet = 1.0f / det;
    s.conic = {cov.z * invdet, -cov.y * invdet, cov.x * invdet, opacity};
    const float mid = 0.5f * (cov.x + cov.z);
    const float root = sqrtf(max(0.1f, mid * mid - det));
    const int radius = ceilf(kind.radius(id) * sqrtf(max(mid + root, mid - root)));
    const float4 ph = transformPoint4x4(p, cam.proj);
    const float invw = 1.0f / (ph.w + 0.0000001f);
    s.xy = {ndc2Pix(ph.x * invw, cam.W), ndc2Pix(ph.y * invw, cam.H)};
    uint2 rect_min, rect_max;
    getRect(s.xy, radius, rect_min, rect_max, cam.grid);
    return (rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) != 0;
}

template <class Kind>
__device__ __forceinline__ bool projectToSlot(
    const Camera& cam, const Kind& kind, uint32_t id,
    const float3& p, const glm::vec3& scale, const glm::vec4& rot, float opacity,
    const Slots& slots, uint32_t slot) {
    Splat s;
    if (!project(cam, kind, id, p, scale, rot, opacity, s)) return false;
    s.tiles = forEachTileTouched(s.xy, s.conic, kind.cutoff(id, s.conic.w), cam.grid, [](uint32_t) {});
    if (s.tiles == 0) return false;
    slots.xy[slot] = s.xy;
    slots.depth[slot] = s.depth;
    slots.conic[slot] = s.conic;
    slots.tiles[slot] = s.tiles;
    return true;
}

__device__ __forceinline__ glm::vec3 computeColorFromSH(
    const float3& p, const float* campos, const glm::vec3* sh, int deg) {
    glm::vec3 dir = glm::vec3(p.x, p.y, p.z) - glm::vec3(campos[0], campos[1], campos[2]);
    dir = dir / glm::length(dir);
    glm::vec3 result = SH_C0 * sh[0];
    if (deg > 0) {
        const float x = dir.x, y = dir.y, z = dir.z;
        result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];
        if (deg > 1) {
            const float xx = x * x, yy = y * y, zz = z * z;
            const float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                SH_C2[0] * xy * sh[4] +
                SH_C2[1] * yz * sh[5] +
                SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
                SH_C2[3] * xz * sh[7] +
                SH_C2[4] * (xx - yy) * sh[8];
            if (deg > 2) {
                result = result +
                    SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
                    SH_C3[1] * xy * z * sh[10] +
                    SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
                    SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
                    SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] +
                    SH_C3[5] * z * (xx - yy) * sh[14] +
                    SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
            }
        }
    }
    return glm::max(result + 0.5f, 0.0f);
}

template <class L0>
__global__ void preprocessL0CUDA(
    Camera cam, L0 l0, uint32_t P,
    const float* __restrict__ means3D, const float* __restrict__ shs, int sh_degree, int sh_coeffs,
    const float* __restrict__ opacities, const float* __restrict__ scales, const float* __restrict__ rotations,
    Slots slots) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    slots.tiles[i] = 0;
    const float3 p = {means3D[3 * i], means3D[3 * i + 1], means3D[3 * i + 2]};
    const glm::vec3 scale(scales[3 * i], scales[3 * i + 1], scales[3 * i + 2]);
    const glm::vec4 rot(rotations[4 * i], rotations[4 * i + 1], rotations[4 * i + 2], rotations[4 * i + 3]);
    if (!projectToSlot(cam, l0, i, p, scale, rot, opacities[i], slots, i)) return;
    const glm::vec3 rgb = computeColorFromSH(
        p, cam.center, reinterpret_cast<const glm::vec3*>(shs) + size_t(i) * sh_coeffs, sh_degree);
    slots.rgb[3 * i] = rgb.x;
    slots.rgb[3 * i + 1] = rgb.y;
    slots.rgb[3 * i + 2] = rgb.z;
}

__global__ void filterAnchorsCUDA(Camera cam, Layers layers, uint8_t* __restrict__ visible) {
    const uint32_t anchor = blockIdx.x * blockDim.x + threadIdx.x;
    if (anchor >= layers.anchors) return;
    const Layer& layer = layers.layer[layers.of(anchor)];
    const uint32_t a = anchor - layer.first;
    const float* s = layer.scaling + 6 * a;
    const float* r = layer.rotation + 4 * a;
    Splat splat;
    visible[anchor] = project(
        cam, Gaussian{}, 0, {layer.anchor[3 * a], layer.anchor[3 * a + 1], layer.anchor[3 * a + 2]},
        glm::vec3(s[0], s[1], s[2]), glm::vec4(r[0], r[1], r[2], r[3]), 1.0f, splat);
}

// first linear layer and ReLU of the three networks of a layer, which have the same input
template <int HIDDEN>
__device__ __forceinline__ void hiddenLayers(
    const float* __restrict__ feat, int feat_dim, const float (&dir)[3], const Mlp (&mlp)[3], float (&h)[3][HIDDEN]) {
    #pragma unroll
    for (int m = 0; m < 3; ++m)
        #pragma unroll
        for (int n = 0; n < HIDDEN; ++n) h[m][n] = mlp[m].b1[n];
    for (int d = 0; d < feat_dim + 3; ++d) {
        const float x = d < feat_dim ? feat[d] : dir[d - feat_dim];
        #pragma unroll
        for (int m = 0; m < 3; ++m)
            #pragma unroll
            for (int n = 0; n < HIDDEN; ++n) h[m][n] = fmaf(x, mlp[m].w1[d * HIDDEN + n], h[m][n]);
    }
    #pragma unroll
    for (int m = 0; m < 3; ++m)
        #pragma unroll
        for (int n = 0; n < HIDDEN; ++n) h[m][n] = fmaxf(0.f, h[m][n]);
}

// value o of the second linear layer
template <int HIDDEN>
__device__ __forceinline__ float output(const float (&h)[HIDDEN], const Mlp& mlp, int out_dim, int o) {
    float v = mlp.b2[o];
    #pragma unroll
    for (int j = 0; j < HIDDEN; ++j) v = fmaf(h[j], mlp.w2[j * out_dim + o], v);
    return v;
}

inline __host__ __device__ int mlpFloats(int in_dim, int hidden, int out_dim) {
    return (in_dim + 1) * hidden + (hidden + 1) * out_dim;
}

__device__ __forceinline__ Mlp loadMlp(const Mlp& mlp, int in_dim, int hidden, int out_dim, float*& shared) {
    const float* from[4] = {mlp.w1, mlp.b1, mlp.w2, mlp.b2};
    const int size[4] = {in_dim * hidden, hidden, hidden * out_dim, out_dim};
    const float* to[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        for (int i = threadIdx.x; i < size[k]; i += blockDim.x) shared[i] = from[k][i];
        to[k] = shared;
        shared += size[k];
    }
    return {to[0], to[1], to[2], to[3]};
}

__device__ __forceinline__ uint32_t lowerBound(const uint32_t* sorted, uint32_t n, uint32_t value) {
    uint32_t lo = 0;
    while (lo < n) {
        const uint32_t mid = (lo + n) / 2;
        if (sorted[mid] < value) lo = mid + 1; else n = mid;
    }
    return lo;
}

// The splats of the visible anchors, one thread an anchor. A block takes its share of every layer in turn.
template <int HIDDEN>
__global__ void __launch_bounds__(kEmitBlock) emitGaussiansCUDA(
    Camera cam, Layers layers, const uint32_t* __restrict__ visible, const Counts* counts, uint32_t capacity,
    uint32_t l0_count, Slots slots) {
    extern __shared__ float shared[];
    const int K = layers.n_offsets;
    const uint32_t num_visible = min(counts->anchors, capacity);
    uint32_t end = 0;
    for (int l = 0; l < layers.count; ++l) {
        const Layer& layer = layers.layer[l];
        const uint32_t begin = end;
        end = l + 1 == layers.count ? num_visible : lowerBound(visible, num_visible, layers.layer[l + 1].first);
        if (layer.hidden != HIDDEN || begin + blockIdx.x * kEmitBlock >= end) continue;

        __syncthreads();
        float* s = shared;
        const int feat_dim = layer.feat_dim, in_dim = feat_dim + 3;
        const Mlp mlp[3] = {loadMlp(layer.opacity, in_dim, HIDDEN, K, s),
                            loadMlp(layer.cov, in_dim, HIDDEN, 7 * K, s),
                            loadMlp(layer.color, in_dim, HIDDEN, 3 * K, s)};
        __syncthreads();

        for (uint32_t v = begin + blockIdx.x * kEmitBlock + threadIdx.x; v < end; v += gridDim.x * kEmitBlock) {
            const uint32_t a = visible[v] - layer.first;
            const uint32_t slot = l0_count + v * K;
            const float3 center = {layer.anchor[3 * a], layer.anchor[3 * a + 1], layer.anchor[3 * a + 2]};
            const float dx = center.x - cam.center[0], dy = center.y - cam.center[1], dz = center.z - cam.center[2];
            const float inv = rsqrtf(dx * dx + dy * dy + dz * dz);
            const float dir[3] = {dx * inv, dy * inv, dz * inv};
            float h[3][HIDDEN];
            hiddenLayers<HIDDEN>(layer.feat + size_t(a) * feat_dim, feat_dim, dir, mlp, h);

            uint64_t drawn = 0;
            for (int k = 0; k < K; ++k) {
                const float opacity = tanhf(output<HIDDEN>(h[0], mlp[0], K, k));
                slots.tiles[slot + k] = 0;
                slots.conic[slot + k].w = opacity;
                drawn |= uint64_t(opacity > 0.f) << k;
            }
            const float* scaling = layer.scaling + 6 * a;
            for (; drawn; drawn &= drawn - 1) {
                const int k = __ffsll(drawn) - 1;
                float c[7];
                #pragma unroll
                for (int i = 0; i < 7; ++i) c[i] = output<HIDDEN>(h[1], mlp[1], 7 * K, 7 * k + i);
                const float norm = rsqrtf(c[3] * c[3] + c[4] * c[4] + c[5] * c[5] + c[6] * c[6] + 1e-30f);
                const glm::vec4 rot(c[3] * norm, c[4] * norm, c[5] * norm, c[6] * norm);
                const glm::vec3 scale(
                    scaling[3] * sigmoid(c[0]), scaling[4] * sigmoid(c[1]), scaling[5] * sigmoid(c[2]));
                const float* offset = layer.offsets + 3 * (size_t(a) * K + k);
                const float3 p = {center.x + offset[0] * scaling[0],
                                  center.y + offset[1] * scaling[1],
                                  center.z + offset[2] * scaling[2]};
                const float opacity = slots.conic[slot + k].w;
                if (!projectToSlot(cam, Gaussian{}, 0, p, scale, rot, opacity, slots, slot + k)) continue;
                #pragma unroll
                for (int ch = 0; ch < 3; ++ch) {
                    const float x = output<HIDDEN>(h[2], mlp[2], 3 * K, 3 * k + ch);
                    slots.rgb[3 * (slot + k) + ch] = layer.color_activation == 0 ? sigmoid(x)
                        : layer.color_activation == 1 ? tanhf(x)
                        : layer.color_activation == 2 ? (sigmoid(x) - 0.5f) * layers.sigmoid_scale : x;
                }
            }
        }
    }
}

template <int HIDDEN>
void emitGaussians(const Camera& cam, const Layers& layers, const uint32_t* visible, const Counts* counts,
                   uint32_t capacity, uint32_t l0_count, const Slots& slots, cudaStream_t stream) {
    const int K = layers.n_offsets;
    uint32_t anchors = 0;
    int floats = 0;
    for (int l = 0; l < layers.count; ++l) {
        const Layer& layer = layers.layer[l];
        if (layer.hidden != HIDDEN) continue;
        const uint32_t next = l + 1 == layers.count ? layers.anchors : layers.layer[l + 1].first;
        const int in_dim = layer.feat_dim + 3;
        anchors = std::max(anchors, next - layer.first);
        floats = std::max(floats, mlpFloats(in_dim, HIDDEN, K) + mlpFloats(in_dim, HIDDEN, 7 * K)
                                  + mlpFloats(in_dim, HIDDEN, 3 * K));
    }
    if (anchors == 0) return;
    int device = 0, sms = 1;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    const size_t shared = floats * sizeof(float);
    int per_sm = 1;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, emitGaussiansCUDA<HIDDEN>, kEmitBlock, shared);
    const int blocks = std::min<int>((anchors + kEmitBlock - 1) / kEmitBlock, sms * std::max(per_sm, 1));
    emitGaussiansCUDA<HIDDEN><<<blocks, kEmitBlock, shared, stream>>>(
        cam, layers, visible, counts, capacity, l0_count, slots);
}

// tiles of a slot, 0 past the last slot in use
struct TilesOfSlot {
    const uint32_t* tiles;
    const Counts* counts;
    uint32_t l0_count, n_offsets;

    __device__ uint32_t operator()(uint32_t slot) const {
        return slot < l0_count || slot - l0_count < counts->anchors * n_offsets ? tiles[slot] : 0;
    }
};

struct SlotDrawn {
    TilesOfSlot tiles;
    __device__ bool operator()(uint32_t slot) const { return tiles(slot) != 0; }
};

struct TilesInOrder {
    const uint32_t *tiles, *order;
    __device__ uint32_t operator()(uint32_t i) const { return tiles[order[i]]; }
};

__global__ void gatherDepthsCUDA(uint32_t n, const uint32_t* __restrict__ slot, const float* __restrict__ depth,
                                 uint32_t* __restrict__ keys) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) keys[i] = __float_as_uint(depth[slot[i]]);
}

template <class L0>
__global__ void duplicateWithKeysNLayers(
    L0 l0, uint32_t l0_count, Layers layers, const uint32_t* __restrict__ visible, dim3 grid,
    uint32_t n, const uint32_t* __restrict__ order, const uint32_t* __restrict__ offsets, Slots slots,
    uint32_t* __restrict__ keys, uint32_t* __restrict__ values) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t slot = order[i];
    const float4 conic = slots.conic[slot];
    const bool is_l0 = slot < l0_count;
    const uint32_t num_layers = layers.count + (l0_count > 0);
    const uint32_t layer = is_l0 ? 0 : layers.of(visible[(slot - l0_count) / layers.n_offsets]) + (l0_count > 0);
    const float cutoff = is_l0 ? l0.cutoff(slot, conic.w) : Gaussian{}.cutoff(slot, conic.w);
    uint32_t off = offsets[i];
    forEachTileTouched(slots.xy[slot], conic, cutoff, grid, [&](uint32_t tile) {
        keys[off] = tile * num_layers + layer;
        values[off] = slot;
        ++off;
    });
}

__global__ void identifyTileRangesNLayers(uint32_t n, const uint32_t* __restrict__ keys, uint2* __restrict__ ranges) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t key = keys[i];
    if (i == 0) ranges[key].x = 0;
    else if (keys[i - 1] != key) {
        ranges[keys[i - 1]].y = i;
        ranges[key].x = i;
    }
    if (i == n - 1) ranges[key].y = n;
}

// a batch of splats of the tile, in shared memory
template <class Param>
struct Batch {
    float2* xy;
    float4* conic;
    float* cutoff;
    float3* rgb;
    Param* param;
};

// False when alpha is below 1/255 at every pixel center from lo to hi: the least squared distance there is above
// the cutoff. It lies at one of the two edges that face the center of the splat. The limit has room for rounding.
__device__ __forceinline__ bool touches(float2 xy, const float4& co, float cutoff, float2 lo, float2 hi) {
    const float x0 = xy.x - hi.x, x1 = xy.x - lo.x, y0 = xy.y - hi.y, y1 = xy.y - lo.y;
    const float x = fminf(fmaxf(0.f, x0), x1), y = fminf(fmaxf(0.f, y0), y1);
    const float y_of_x = fminf(fmaxf(-co.y * x / co.z, y0), y1), x_of_y = fminf(fmaxf(-co.y * y / co.x, x0), x1);
    const float at_x = co.x * x * x + 2.f * co.y * x * y_of_x + co.z * y_of_x * y_of_x;
    const float at_y = co.x * x_of_y * x_of_y + 2.f * co.y * x_of_y * y + co.z * y * y;
    const float far_x = fmaxf(fabsf(x0), fabsf(x1)), far_y = fmaxf(fabsf(y0), fabsf(y1));
    const float limit = 1.001f * cutoff + 0.01f + 2e-6f * (co.x * far_x * far_x + co.z * far_y * far_y);
    return !(fminf(at_x, at_y) > limit);
}

// one layer over the background, front to back; a warp has 8 x 4 pixels and skips the splats that do not touch them
template <class Kind>
__device__ __forceinline__ float3 blendLayer(
    const Kind& kind, uint2 range, const uint32_t* __restrict__ list, const Slots& slots,
    const Batch<typename Kind::Param>& batch, float2 pixf, bool inside, const float* __restrict__ bg) {
    const int thread = threadIdx.x, lane = thread & 31;
    const float2 lo = {pixf.x - (lane & 7), pixf.y - (lane >> 3)}, hi = {lo.x + 7, lo.y + 3};
    float3 C = {0.f, 0.f, 0.f};
    float T = 1.f;
    bool done = !inside;
    for (uint32_t first = range.x; first < range.y; first += BLOCK_SIZE) {
        if (__syncthreads_count(done) == BLOCK_SIZE) break;
        if (first + thread < range.y) {
            const uint32_t slot = list[first + thread];
            const float4 conic = slots.conic[slot];
            batch.xy[thread] = slots.xy[slot];
            batch.conic[thread] = conic;
            batch.cutoff[thread] = kind.cutoff(slot, conic.w);
            batch.rgb[thread] = {slots.rgb[3 * slot], slots.rgb[3 * slot + 1], slots.rgb[3 * slot + 2]};
            batch.param[thread] = kind.param(slot);
        }
        __syncthreads();
        const int n = min(uint32_t(BLOCK_SIZE), range.y - first);
        for (int j0 = 0; j0 < n; j0 += 32) {
            if (__all_sync(kFullMask, done)) break;
            const int own = j0 + lane;
            unsigned mask = __ballot_sync(
                kFullMask, own < n && touches(batch.xy[own], batch.conic[own], batch.cutoff[own], lo, hi));
            while (mask && !done) {
                const int j = j0 + __ffs(mask) - 1;
                mask &= mask - 1;
                const float2 d = {batch.xy[j].x - pixf.x, batch.xy[j].y - pixf.y};
                float alpha;
                if (!Kind::alpha(batch.conic[j], d, batch.param[j], alpha)) continue;
                const float next = T * (1.f - alpha);
                if (next < 0.0001f) {
                    done = true;
                    continue;
                }
                const float3 rgb = batch.rgb[j];
                C.x += rgb.x * alpha * T;
                C.y += rgb.y * alpha * T;
                C.z += rgb.z * alpha * T;
                T = next;
            }
        }
    }
    __syncthreads();
    return {C.x + T * bg[0], C.y + T * bg[1], C.z + T * bg[2]};
}

template <class L0>
__global__ void __launch_bounds__(BLOCK_SIZE) renderNLayersCUDA(
    L0 l0, bool has_l0, int num_layers, const uint2* __restrict__ ranges, const uint32_t* __restrict__ list,
    Slots slots, int W, int H, const float* __restrict__ bg, const float* __restrict__ base_image,
    float* __restrict__ out) {
    const uint32_t tile = blockIdx.y * gridDim.x + blockIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int x = blockIdx.x * BLOCK_X + warp % 2 * 8 + lane % 8, y = blockIdx.y * BLOCK_Y + warp / 2 * 4 + lane / 8;
    const bool inside = x < W && y < H;
    const int pixel = y * W + x, HW = H * W;
    const float2 pixf = {float(x), float(y)};

    __shared__ float2 s_xy[BLOCK_SIZE];
    __shared__ float4 s_conic[BLOCK_SIZE];
    __shared__ float s_cutoff[BLOCK_SIZE];
    __shared__ float3 s_rgb[BLOCK_SIZE];
    __shared__ typename L0::Param s_param[BLOCK_SIZE];
    __shared__ Gaussian::Param s_none[BLOCK_SIZE];

    float3 color = {0.f, 0.f, 0.f};
    if (base_image && inside) color = {base_image[pixel], base_image[HW + pixel], base_image[2 * HW + pixel]};
    for (int l = 0; l < num_layers; ++l) {
        const uint2 range = ranges[tile * num_layers + l];
        float3 c;
        if (!std::is_same<L0, Gaussian>::value && has_l0 && l == 0)
            c = blendLayer<L0>(l0, range, list, slots, {s_xy, s_conic, s_cutoff, s_rgb, s_param}, pixf, inside, bg);
        else
            c = blendLayer<Gaussian>({}, range, list, slots, {s_xy, s_conic, s_cutoff, s_rgb, s_none}, pixf, inside, bg);
        color.x += c.x;
        color.y += c.y;
        color.z += c.z;
    }
    if (inside) {
        out[pixel] = fminf(fmaxf(color.x, 0.f), 1.f);
        out[HW + pixel] = fminf(fmaxf(color.y, 0.f), 1.f);
        out[2 * HW + pixel] = fminf(fmaxf(color.z, 0.f), 1.f);
    }
}

inline void check(cudaError_t e, const char* where) {
    TORCH_CHECK(e == cudaSuccess, "N layers: ", where, ": ", cudaGetErrorString(e));
}

inline void checkLaunch(const char* where) {
    check(cudaGetLastError(), where);
}

inline uint32_t blocksOf256(uint32_t n) {
    return (n + 255) / 256;
}

// Hands out aligned parts of a buffer; without one it only adds up their size.
struct Parts {
    char* buffer = nullptr;
    size_t bytes = 0;

    template <class T>
    T* take(size_t n) {
        T* part = reinterpret_cast<T*>(buffer + bytes);
        bytes += (n * sizeof(T) + 255) / 256 * 256;
        return part;
    }
};

inline char* reserve(torch::Tensor& buffer, size_t bytes, size_t wish, const torch::TensorOptions& options) {
    if (!buffer.defined() || size_t(buffer.numel()) < bytes) {
        buffer = torch::Tensor();  // freed first
        buffer = torch::empty({int64_t(std::max(bytes, wish))}, options.dtype(torch::kByte));
    }
    return reinterpret_cast<char*>(buffer.data_ptr<uint8_t>());
}

template <class L0>
torch::Tensor render(
    NLayersWorkspace& ws, const L0& l0, const torch::Tensor& background, const torch::Tensor& base_image,
    const Tensors& l0_tensors, int sh_degree,
    const std::vector<Tensors>& layer_tensors, const std::vector<int>& color_activation_type, float sigmoid_scale,
    const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix, const torch::Tensor& campos,
    float tan_fovx, float tan_fovy, int H, int W) {
    // MLP weights and camera matrices can be views
    Tensors keep;
    auto data = [&](const torch::Tensor& t) {
        TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat, "N layers: expects float CUDA tensors");
        keep.push_back(t.contiguous());
        return keep.back().data_ptr<float>();
    };

    const Camera cam = {data(viewmatrix), data(projmatrix), data(campos), W, H,
                        W / (2.f * tan_fovx), H / (2.f * tan_fovy), tan_fovx, tan_fovy,
                        dim3((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1)};

    Layers layers = {};
    layers.count = layer_tensors.size();
    layers.sigmoid_scale = sigmoid_scale;
    layers.n_offsets = layers.count ? layer_tensors[0][2].size(1) : 1;
    TORCH_CHECK(layers.count <= kMaxLayers, "N layers: at most ", kMaxLayers, " layers");
    TORCH_CHECK(int(color_activation_type.size()) == layers.count, "N layers: one color activation a layer");
    const int K = layers.n_offsets;
    TORCH_CHECK(K <= 64, "N layers: at most 64 offsets an anchor");
    for (int l = 0; l < layers.count; ++l) {
        const Tensors& t = layer_tensors[l];
        TORCH_CHECK(t.size() == 17, "N layers: a layer is 5 anchor and 12 MLP tensors");
        const int64_t A = t[0].size(0);
        TORCH_CHECK(t[0].size(1) == 3 && t[1].size(0) == A && t[2].size(0) == A && t[2].size(1) == K &&
                    t[3].size(0) == A && t[3].size(1) == 6 && t[4].size(0) == A && t[4].size(1) == 4,
                    "N layers: bad anchor tensors");
        const int hidden = t[5].size(1);
        TORCH_CHECK(hidden == 16 || hidden == 32, "N layers: hidden must be 16 or 32");
        auto mlp = [&](int i) { return Mlp{data(t[i]), data(t[i + 1]), data(t[i + 2]), data(t[i + 3])}; };
        layers.layer[l] = {data(t[0]), data(t[1]), data(t[2]), data(t[3]), data(t[4]), mlp(5), mlp(9), mlp(13),
                           layers.anchors, int(t[1].size(1)), hidden, color_activation_type[l]};
        layers.anchors += A;
    }
    const uint32_t P0 = l0_tensors.empty() ? 0 : l0_tensors[0].size(0);
    const uint32_t num_layers = layers.count + (P0 > 0);
    const float* bg = data(background);
    const float* base = nullptr;
    if (base_image.defined() && base_image.numel() > 0) {
        TORCH_CHECK(base_image.dim() == 3 && base_image.size(0) == 3 && base_image.size(1) == H &&
                    base_image.size(2) == W, "N layers: base_image must be [3, H, W]");
        base = data(base_image);
    }

    if (!ws.stream) {
        check(cudaStreamCreateWithFlags(&ws.stream, cudaStreamNonBlocking), "stream");
        check(cudaEventCreateWithFlags(&ws.ready, cudaEventDisableTiming), "event");
        check(cudaEventCreateWithFlags(&ws.done, cudaEventDisableTiming), "event");
    }

    // 1. splats: L0 on the default stream, beside it the anchors of the other layers
    const auto options = background.options();
    const thrust::counting_iterator<uint32_t> index(0);
    uint8_t* flags = nullptr;
    uint32_t *visible = nullptr, *order[2] = {}, *depth_keys[2] = {};
    Counts *device_counts = nullptr, counts;
    Slots slots;
    for (;;) {
        ws.anchors = std::min(layers.anchors, std::max(ws.anchors, 1u << 14));
        const uint32_t num_slots = P0 + ws.anchors * K;
        size_t select_anchors = 0, select_slots = 0, sum = 0;
        cub::DeviceSelect::Flagged(nullptr, select_anchors, index, flags, visible, &device_counts->anchors,
                                   layers.anchors);
        cub::DeviceSelect::If(nullptr, select_slots, index, visible, &device_counts->splats, num_slots, SlotDrawn{});
        cub::DeviceReduce::Sum(nullptr, sum, thrust::make_transform_iterator(index, TilesOfSlot{}),
                               &device_counts->entries, num_slots);
        char *anchor_temp = nullptr, *slot_temp = nullptr;
        Parts parts;
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) parts = {reserve(ws.slots, parts.bytes, 0, options)};
            device_counts = parts.take<Counts>(1);
            flags = parts.take<uint8_t>(layers.anchors);
            visible = parts.take<uint32_t>(layers.anchors);
            slots = {parts.take<float2>(num_slots), parts.take<float>(num_slots), parts.take<float4>(num_slots),
                     parts.take<float>(3 * size_t(num_slots)), parts.take<uint32_t>(num_slots)};
            order[0] = parts.take<uint32_t>(num_slots);
            anchor_temp = parts.take<char>(select_anchors);
            slot_temp = parts.take<char>(std::max(select_slots, sum));
        }

        check(cudaMemsetAsync(device_counts, 0, sizeof(Counts)), "memset");
        const cudaStream_t stream = P0 > 0 ? ws.stream : nullptr;
        if (layers.anchors > 0) {
            if (stream) {
                check(cudaEventRecord(ws.ready), "record");
                check(cudaStreamWaitEvent(stream, ws.ready), "wait");
            }
            filterAnchorsCUDA<<<blocksOf256(layers.anchors), 256, 0, stream>>>(cam, layers, flags);
            check(cub::DeviceSelect::Flagged(anchor_temp, select_anchors, index, flags, visible,
                                             &device_counts->anchors, layers.anchors, stream), "visible anchors");
            emitGaussians<16>(cam, layers, visible, device_counts, ws.anchors, P0, slots, stream);
            emitGaussians<32>(cam, layers, visible, device_counts, ws.anchors, P0, slots, stream);
            checkLaunch("emit");
            if (stream) check(cudaEventRecord(ws.done, stream), "record");
        }
        if (P0 > 0) {
            const Tensors& t = l0_tensors;
            preprocessL0CUDA<L0><<<blocksOf256(P0), 256>>>(
                cam, l0, P0, data(t[0]), data(t[1]), sh_degree, int(t[1].size(1)), data(t[2]), data(t[3]), data(t[4]),
                slots);
            checkLaunch("preprocess");
            if (layers.anchors > 0) check(cudaStreamWaitEvent(nullptr, ws.done), "wait");
        }
        const TilesOfSlot tiles_of = {slots.tiles, device_counts, P0, uint32_t(K)};
        check(cub::DeviceSelect::If(slot_temp, select_slots, index, order[0], &device_counts->splats, num_slots,
                                    SlotDrawn{tiles_of}), "drawn splats");
        check(cub::DeviceReduce::Sum(slot_temp, sum, thrust::make_transform_iterator(index, tiles_of),
                                     &device_counts->entries, num_slots), "entries");
        check(cudaMemcpy(&counts, device_counts, sizeof(Counts), cudaMemcpyDeviceToHost), "counts");
        if (counts.anchors <= ws.anchors) break;
        ws.anchors = counts.anchors + counts.anchors / 4;  // more visible anchors than slots: once more
    }

    // 2. order: all splats by depth, then their (tile, layer) pairs with a stable sort, which keeps the depth order
    const uint32_t V = counts.splats, D = counts.entries, num_keys = cam.grid.x * cam.grid.y * num_layers;
    int key_bits = 1;
    while (key_bits < 32 && num_keys > 1u << key_bits) ++key_bits;
    size_t depth_sort = 0, scan = 0, tile_sort = 0;
    cub::DoubleBuffer<uint32_t> none;
    cub::DeviceRadixSort::SortPairs(nullptr, depth_sort, none, none, V);
    cub::DeviceScan::ExclusiveSum(nullptr, scan, thrust::make_transform_iterator(index, TilesInOrder{}), order[0], V);
    cub::DeviceRadixSort::SortPairs(nullptr, tile_sort, none, none, D, 0, key_bits);
    uint32_t *offsets = nullptr, *keys[2] = {}, *values[2] = {};
    uint2* ranges = nullptr;
    char* temp = nullptr;
    Parts parts;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) parts = {reserve(ws.entries, parts.bytes, parts.bytes + parts.bytes / 4, options)};
        ranges = parts.take<uint2>(num_keys);
        temp = parts.take<char>(std::max({depth_sort, scan, tile_sort}));
        offsets = parts.take<uint32_t>(V);
        order[1] = parts.take<uint32_t>(V);
        for (int k = 0; k < 2; ++k) {
            depth_keys[k] = parts.take<uint32_t>(V);
            keys[k] = parts.take<uint32_t>(D);
            values[k] = parts.take<uint32_t>(D);
        }
    }
    cub::DoubleBuffer<uint32_t> depth_db(depth_keys[0], depth_keys[1]), order_db(order[0], order[1]);
    cub::DoubleBuffer<uint32_t> key_db(keys[0], keys[1]), value_db(values[0], values[1]);
    check(cudaMemsetAsync(ranges, 0, sizeof(uint2) * num_keys), "memset");
    if (D > 0) {
        gatherDepthsCUDA<<<blocksOf256(V), 256>>>(V, order[0], slots.depth, depth_keys[0]);
        check(cub::DeviceRadixSort::SortPairs(temp, depth_sort, depth_db, order_db, V), "depth sort");
        const uint32_t* sorted = order_db.Current();
        check(cub::DeviceScan::ExclusiveSum(temp, scan, thrust::make_transform_iterator(
            index, TilesInOrder{slots.tiles, sorted}), offsets, V), "scan");
        duplicateWithKeysNLayers<L0><<<blocksOf256(V), 256>>>(
            l0, P0, layers, visible, cam.grid, V, sorted, offsets, slots, keys[0], values[0]);
        check(cub::DeviceRadixSort::SortPairs(temp, tile_sort, key_db, value_db, D, 0, key_bits), "tile sort");
        identifyTileRangesNLayers<<<blocksOf256(D), 256>>>(D, key_db.Current(), ranges);
        checkLaunch("order");
    }

    // 3. blend
    torch::Tensor out = torch::empty({3, H, W}, options);
    renderNLayersCUDA<L0><<<cam.grid, BLOCK_SIZE>>>(
        l0, P0 > 0, num_layers, ranges, value_db.Current(), slots, W, H, bg, base, out.data_ptr<float>());
    checkLaunch("render");
    return out;
}

}
}
