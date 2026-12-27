// Per-Gaussian backward strategy adapted from Taming-3DGS (MIT, painters/cuda/LICENSE_TAMING_3DGS.md).
#include "submodules/gsplat/cuda/csrc/bindings.h"
#include "submodules/gsplat/cuda/csrc/helpers.cuh"
#include "submodules/gsplat/cuda/csrc/types.cuh"
#include "gsplat_fast.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

namespace gsplat {

namespace cg = cooperative_groups;

template <uint32_t COLOR_DIM, typename S>
__global__ void rasterize_to_pixels_bwd_fast_kernel(
    const uint32_t C,
    const uint32_t N,
    const uint32_t n_isects,
    const uint32_t B,
    const bool packed,
    const vec2<S> *__restrict__ means2d,
    const vec3<S> *__restrict__ conics,
    const S *__restrict__ colors,
    const S *__restrict__ opacities,
    const S *__restrict__ betas,
    const S *__restrict__ backgrounds,
    const bool *__restrict__ masks,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const int32_t *__restrict__ tile_offsets,
    const int32_t *__restrict__ flatten_ids,
    const S *__restrict__ render_colors,
    const S *__restrict__ render_alphas,
    const int32_t *__restrict__ last_ids,
    const int32_t *__restrict__ per_tile_bucket_offset,
    const int32_t *__restrict__ bucket_to_tile,
    const S *__restrict__ sampled_T,
    const S *__restrict__ sampled_ar,
    const int32_t *__restrict__ max_contrib,
    const S *__restrict__ v_render_colors,
    const S *__restrict__ v_render_alphas,
    vec2<S> *__restrict__ v_means2d_abs,
    vec2<S> *__restrict__ v_means2d,
    vec3<S> *__restrict__ v_conics,
    S *__restrict__ v_colors,
    S *__restrict__ v_opacities,
    S *__restrict__ v_betas
) {
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);
    const uint32_t gb = block.group_index().x * warp.meta_group_size() +
                        warp.meta_group_rank();
    if (gb >= B) {
        return;
    }
    const uint32_t bsz = tile_size * tile_size;

    const int32_t tile_id_global = bucket_to_tile[gb];
    const int32_t camera_id = tile_id_global / (int32_t)(tile_height * tile_width);
    const int32_t tile_id = tile_id_global % (int32_t)(tile_height * tile_width);

    if (masks != nullptr && !masks[tile_id_global]) {
        return;
    }

    const int32_t range_start = tile_offsets[tile_id_global];
    const int32_t range_end =
        (tile_id_global == (int32_t)(C * tile_height * tile_width) - 1)
            ? (int32_t)n_isects
            : tile_offsets[tile_id_global + 1];
    const int32_t n_in_tile = range_end - range_start;

    const uint32_t bbm =
        (tile_id_global == 0) ? 0u : (uint32_t)per_tile_bucket_offset[tile_id_global - 1];
    const uint32_t bucket_in_tile = gb - bbm;
    if ((int32_t)(bucket_in_tile * 32u) >= max_contrib[tile_id_global]) {
        return;
    }

    const int32_t splat_in_tile = (int32_t)(bucket_in_tile * 32u) + (int32_t)warp.thread_rank();
    const bool valid_splat = splat_in_tile < n_in_tile;

    int32_t g = 0;
    vec2<S> xy = {0.f, 0.f};
    vec3<S> conic = {0.f, 0.f, 0.f};
    S opac = 0.f, beta = 0.f;
    S c[COLOR_DIM] = {0.f};
    if (valid_splat) {
        g = flatten_ids[range_start + splat_in_tile];
        xy = means2d[g];
        conic = conics[g];
        opac = opacities[g];
        beta = betas[g];
        GSPLAT_PRAGMA_UNROLL
        for (uint32_t k = 0; k < COLOR_DIM; ++k) {
            c[k] = colors[g * COLOR_DIM + k];
        }
    }

    vec2<S> acc_xy = {0.f, 0.f}, acc_xy_abs = {0.f, 0.f};
    vec3<S> acc_conic = {0.f, 0.f, 0.f};
    S acc_opac = 0.f, acc_beta = 0.f;
    S acc_rgb[COLOR_DIM] = {0.f};

    const uint32_t hb = tile_width;
    const uint2 pix_min = {
        (uint32_t)(tile_id % (int32_t)hb) * tile_size,
        (uint32_t)(tile_id / (int32_t)hb) * tile_size};

    const S *rc = render_colors + (size_t)camera_id * image_height * image_width * COLOR_DIM;
    const S *ra_img = render_alphas + (size_t)camera_id * image_height * image_width;
    const int32_t *lid = last_ids + (size_t)camera_id * image_height * image_width;
    const S *vrc = v_render_colors + (size_t)camera_id * image_height * image_width * COLOR_DIM;
    const S *vra = v_render_alphas + (size_t)camera_id * image_height * image_width;
    const S *bg = (backgrounds == nullptr) ? nullptr : backgrounds + camera_id * COLOR_DIM;

    S T = 0.f, T_final = 0.f, suffix[COLOR_DIM] = {0.f}, vpix[COLOR_DIM] = {0.f}, vpa = 0.f;
    S last_contrib = 0.f;

    for (int32_t i = 0; i < (int32_t)bsz + 31; ++i) {
        T = warp.shfl_up(T, 1);
        T_final = warp.shfl_up(T_final, 1);
        vpa = warp.shfl_up(vpa, 1);
        last_contrib = warp.shfl_up(last_contrib, 1);
        GSPLAT_PRAGMA_UNROLL
        for (uint32_t k = 0; k < COLOR_DIM; ++k) {
            suffix[k] = warp.shfl_up(suffix[k], 1);
            vpix[k] = warp.shfl_up(vpix[k], 1);
        }

        const int32_t idx = i - (int32_t)warp.thread_rank();
        const uint32_t pxx = pix_min.x + (uint32_t)(idx % (int32_t)tile_size);
        const uint32_t pyy = pix_min.y + (uint32_t)(idx / (int32_t)tile_size);
        const bool valid_pixel =
            idx >= 0 && idx < (int32_t)bsz && pxx < image_width && pyy < image_height;

        if (warp.thread_rank() == 0 && idx >= 0 && idx < (int32_t)bsz) {
            if (valid_pixel) {
                const size_t pid = (size_t)pyy * image_width + pxx;
                T = sampled_T[(size_t)gb * bsz + (size_t)idx];
                T_final = 1.0f - ra_img[pid];
                last_contrib = (S)(lid[pid] - range_start + 1);
                vpa = vra[pid];
                GSPLAT_PRAGMA_UNROLL
                for (uint32_t k = 0; k < COLOR_DIM; ++k) {
                    const S pix_out =
                        rc[pid * COLOR_DIM + k] - (bg == nullptr ? 0.f : T_final * bg[k]);
                    suffix[k] =
                        pix_out - sampled_ar[((size_t)gb * COLOR_DIM + k) * bsz + (size_t)idx];
                    vpix[k] = vrc[pid * COLOR_DIM + k];
                }
            } else {
                T = 0.f; T_final = 0.f; vpa = 0.f; last_contrib = 0.f;
                GSPLAT_PRAGMA_UNROLL
                for (uint32_t k = 0; k < COLOR_DIM; ++k) { suffix[k] = 0.f; vpix[k] = 0.f; }
            }
        }

        if (!(valid_splat && valid_pixel)) {
            continue;
        }
        if ((S)splat_in_tile >= last_contrib) {
            continue;
        }

        const S px = (S)pxx + 0.5f;
        const S py = (S)pyy + 0.5f;
        const vec2<S> delta = {xy.x - px, xy.y - py};
        const S sigma = (conic.x * delta.x * delta.x +
                         conic.z * delta.y * delta.y) +
                        2.f * conic.y * delta.x * delta.y;
        if (sigma < 0.f || sigma >= 1.f) {
            continue;
        }
        const S one_m_sig = 1.0f - sigma;
        const S vis = __powf(one_m_sig, beta);
        const S alpha = min(0.999f, opac * vis);

        const S ra = 1.0f / (1.0f - alpha);
        const S fac = alpha * T;
        GSPLAT_PRAGMA_UNROLL
        for (uint32_t k = 0; k < COLOR_DIM; ++k) {
            suffix[k] -= c[k] * fac;
        }
        S v_alpha = 0.f;
        GSPLAT_PRAGMA_UNROLL
        for (uint32_t k = 0; k < COLOR_DIM; ++k) {
            acc_rgb[k] += fac * vpix[k];
            v_alpha += (c[k] * T - suffix[k] * ra) * vpix[k];
        }
        v_alpha += T_final * ra * vpa;
        if (bg != nullptr) {
            S accum = 0.f;
            GSPLAT_PRAGMA_UNROLL
            for (uint32_t k = 0; k < COLOR_DIM; ++k) {
                accum += bg[k] * vpix[k];
            }
            v_alpha += -T_final * ra * accum;
        }
        if (opac * vis <= 0.999f) {
            const S v_sigma =
                -v_alpha * opac * beta * __powf(one_m_sig, beta - 1.f);
            acc_conic.x += v_sigma * delta.x * delta.x;
            acc_conic.y += 2.f * v_sigma * delta.x * delta.y;
            acc_conic.z += v_sigma * delta.y * delta.y;
            const S vx = 2.f * v_sigma * (conic.x * delta.x + conic.y * delta.y);
            const S vy = 2.f * v_sigma * (conic.y * delta.x + conic.z * delta.y);
            acc_xy.x += vx;
            acc_xy.y += vy;
            if (v_means2d_abs != nullptr) {
                acc_xy_abs.x += abs(vx);
                acc_xy_abs.y += abs(vy);
            }
            acc_opac += vis * v_alpha;
            acc_beta += v_alpha * opac * vis * __logf(one_m_sig);
        }
        T *= (1.0f - alpha);
    }

    if (!valid_splat) {
        return;
    }
    S *v_rgb_ptr = (S *)(v_colors) + COLOR_DIM * g;
    GSPLAT_PRAGMA_UNROLL
    for (uint32_t k = 0; k < COLOR_DIM; ++k) {
        gpuAtomicAdd(v_rgb_ptr + k, acc_rgb[k]);
    }
    S *v_conic_ptr = (S *)(v_conics) + 3 * g;
    gpuAtomicAdd(v_conic_ptr, acc_conic.x);
    gpuAtomicAdd(v_conic_ptr + 1, acc_conic.y);
    gpuAtomicAdd(v_conic_ptr + 2, acc_conic.z);
    S *v_xy_ptr = (S *)(v_means2d) + 2 * g;
    gpuAtomicAdd(v_xy_ptr, acc_xy.x);
    gpuAtomicAdd(v_xy_ptr + 1, acc_xy.y);
    if (v_means2d_abs != nullptr) {
        S *v_xy_abs_ptr = (S *)(v_means2d_abs) + 2 * g;
        gpuAtomicAdd(v_xy_abs_ptr, acc_xy_abs.x);
        gpuAtomicAdd(v_xy_abs_ptr + 1, acc_xy_abs.y);
    }
    gpuAtomicAdd(v_opacities + g, acc_opac);
    gpuAtomicAdd(v_betas + g, acc_beta);
}

template <uint32_t CDIM>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
call_kernel_with_dim(
    const torch::Tensor &means2d,
    const torch::Tensor &conics,
    const torch::Tensor &colors,
    const torch::Tensor &opacities,
    const torch::Tensor &betas,
    const at::optional<torch::Tensor> &backgrounds,
    const at::optional<torch::Tensor> &masks,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &flatten_ids,
    const torch::Tensor &render_colors,
    const torch::Tensor &render_alphas,
    const torch::Tensor &last_ids,
    const torch::Tensor &per_tile_bucket_offset,
    const torch::Tensor &bucket_to_tile,
    const torch::Tensor &sampled_T,
    const torch::Tensor &sampled_ar,
    const torch::Tensor &max_contrib,
    const torch::Tensor &v_render_colors,
    const torch::Tensor &v_render_alphas,
    bool absgrad
) {
    GSPLAT_DEVICE_GUARD(means2d);
    GSPLAT_CHECK_INPUT(betas);
    GSPLAT_CHECK_INPUT(means2d);
    GSPLAT_CHECK_INPUT(conics);
    GSPLAT_CHECK_INPUT(colors);
    GSPLAT_CHECK_INPUT(opacities);
    GSPLAT_CHECK_INPUT(tile_offsets);
    GSPLAT_CHECK_INPUT(flatten_ids);
    GSPLAT_CHECK_INPUT(render_colors);
    GSPLAT_CHECK_INPUT(render_alphas);
    GSPLAT_CHECK_INPUT(last_ids);
    GSPLAT_CHECK_INPUT(per_tile_bucket_offset);
    GSPLAT_CHECK_INPUT(bucket_to_tile);
    GSPLAT_CHECK_INPUT(sampled_T);
    GSPLAT_CHECK_INPUT(sampled_ar);
    GSPLAT_CHECK_INPUT(max_contrib);
    GSPLAT_CHECK_INPUT(v_render_colors);
    GSPLAT_CHECK_INPUT(v_render_alphas);
    if (backgrounds.has_value()) { GSPLAT_CHECK_INPUT(backgrounds.value()); }
    if (masks.has_value()) { GSPLAT_CHECK_INPUT(masks.value()); }

    bool packed = means2d.dim() == 2;
    uint32_t C = tile_offsets.size(0);
    uint32_t N = packed ? 0 : means2d.size(1);
    uint32_t tile_height = tile_offsets.size(1);
    uint32_t tile_width = tile_offsets.size(2);
    uint32_t n_isects = flatten_ids.size(0);
    uint32_t B = bucket_to_tile.size(0);

    torch::Tensor v_means2d = torch::zeros_like(means2d);
    torch::Tensor v_conics = torch::zeros_like(conics);
    torch::Tensor v_colors = torch::zeros_like(colors);
    torch::Tensor v_opacities = torch::zeros_like(opacities);
    torch::Tensor v_betas = torch::zeros_like(betas);
    torch::Tensor v_means2d_abs;
    if (absgrad) { v_means2d_abs = torch::zeros_like(means2d); }

    if (B > 0) {
        const uint32_t WARPS = 8;
        const uint32_t threads = WARPS * 32;
        const uint32_t blocks = (B + WARPS - 1) / WARPS;
        at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
        rasterize_to_pixels_bwd_fast_kernel<CDIM, float>
            <<<blocks, threads, 0, stream>>>(
                C, N, n_isects, B, packed,
                reinterpret_cast<vec2<float> *>(means2d.data_ptr<float>()),
                reinterpret_cast<vec3<float> *>(conics.data_ptr<float>()),
                colors.data_ptr<float>(),
                opacities.data_ptr<float>(),
                betas.data_ptr<float>(),
                backgrounds.has_value() ? backgrounds.value().data_ptr<float>() : nullptr,
                masks.has_value() ? masks.value().data_ptr<bool>() : nullptr,
                image_width, image_height, tile_size, tile_width, tile_height,
                tile_offsets.data_ptr<int32_t>(),
                flatten_ids.data_ptr<int32_t>(),
                render_colors.data_ptr<float>(),
                render_alphas.data_ptr<float>(),
                last_ids.data_ptr<int32_t>(),
                per_tile_bucket_offset.data_ptr<int32_t>(),
                bucket_to_tile.data_ptr<int32_t>(),
                sampled_T.data_ptr<float>(),
                sampled_ar.data_ptr<float>(),
                max_contrib.data_ptr<int32_t>(),
                v_render_colors.data_ptr<float>(),
                v_render_alphas.data_ptr<float>(),
                absgrad ? reinterpret_cast<vec2<float> *>(v_means2d_abs.data_ptr<float>())
                        : nullptr,
                reinterpret_cast<vec2<float> *>(v_means2d.data_ptr<float>()),
                reinterpret_cast<vec3<float> *>(v_conics.data_ptr<float>()),
                v_colors.data_ptr<float>(),
                v_opacities.data_ptr<float>(),
                v_betas.data_ptr<float>()
            );
    }
    return std::make_tuple(v_means2d_abs, v_means2d, v_conics, v_colors,
                           v_opacities, v_betas);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor>
rasterize_to_pixels_bwd_fast_tensor(
    const torch::Tensor &means2d,
    const torch::Tensor &conics,
    const torch::Tensor &colors,
    const torch::Tensor &opacities,
    const torch::Tensor &betas,
    const at::optional<torch::Tensor> &backgrounds,
    const at::optional<torch::Tensor> &masks,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &flatten_ids,
    const torch::Tensor &render_colors,
    const torch::Tensor &render_alphas,
    const torch::Tensor &last_ids,
    const torch::Tensor &per_tile_bucket_offset,
    const torch::Tensor &bucket_to_tile,
    const torch::Tensor &sampled_T,
    const torch::Tensor &sampled_ar,
    const torch::Tensor &max_contrib,
    const torch::Tensor &v_render_colors,
    const torch::Tensor &v_render_alphas,
    bool absgrad
) {
    GSPLAT_CHECK_INPUT(colors);
    uint32_t channels = colors.size(-1);

#define __GS__CALL_BWDFAST_(N)                                                 \
    case N:                                                                    \
        return call_kernel_with_dim<N>(                                        \
            means2d, conics, colors, opacities, betas, backgrounds, masks,     \
            image_width, image_height, tile_size, tile_offsets, flatten_ids,   \
            render_colors, render_alphas, last_ids,                            \
            per_tile_bucket_offset, bucket_to_tile, sampled_T, sampled_ar,     \
            max_contrib, v_render_colors, v_render_alphas, absgrad);

    switch (channels) {
        __GS__CALL_BWDFAST_(1)
        __GS__CALL_BWDFAST_(2)
        __GS__CALL_BWDFAST_(3)
        __GS__CALL_BWDFAST_(4)
        __GS__CALL_BWDFAST_(5)
    default:
        AT_ERROR("Unsupported number of channels: ", channels);
    }
}

}
