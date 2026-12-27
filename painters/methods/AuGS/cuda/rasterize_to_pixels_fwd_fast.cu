#include "submodules/gsplat/gsplat/cuda/csrc/bindings.h"
#include "submodules/gsplat/gsplat/cuda/csrc/helpers.cuh"
#include "submodules/gsplat/gsplat/cuda/csrc/types.cuh"
#include "gsplat_fast.h"
#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

namespace gsplat {

namespace cg = cooperative_groups;

template <uint32_t COLOR_DIM, typename S>
__global__ void rasterize_to_pixels_fwd_fast_kernel(
    const uint32_t C,
    const uint32_t N,
    const uint32_t n_isects,
    const bool packed,
    const vec2<S> *__restrict__ means2d,
    const vec3<S> *__restrict__ conics,
    const S *__restrict__ colors,
    const S *__restrict__ opacities,
    const S *__restrict__ backgrounds,
    const bool *__restrict__ masks,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const int32_t *__restrict__ tile_offsets,
    const int32_t *__restrict__ flatten_ids,
    S *__restrict__ render_colors,
    S *__restrict__ render_alphas,
    int32_t *__restrict__ last_ids,
    int32_t *__restrict__ depth_idx,
    bool *__restrict__ is_used,
    const int32_t *__restrict__ per_tile_bucket_offset,
    S *__restrict__ sampled_T,
    S *__restrict__ sampled_ar,
    int32_t *__restrict__ max_contrib
) {

    auto block = cg::this_thread_block();
    int32_t camera_id = block.group_index().x;
    int32_t tile_id =
        block.group_index().y * tile_width + block.group_index().z;
    uint32_t i = block.group_index().y * tile_size + block.thread_index().y;
    uint32_t j = block.group_index().z * tile_size + block.thread_index().x;

    tile_offsets += camera_id * tile_height * tile_width;
    render_colors += camera_id * image_height * image_width * COLOR_DIM;
    render_alphas += camera_id * image_height * image_width;
    last_ids += camera_id * image_height * image_width;
    depth_idx += camera_id * image_height * image_width;
    if (backgrounds != nullptr) {
        backgrounds += camera_id * COLOR_DIM;
    }
    if (masks != nullptr) {
        masks += camera_id * tile_height * tile_width;
    }

    const int32_t tile_id_global =
        camera_id * tile_height * tile_width + tile_id;
    const uint32_t bucket_base =
        (tile_id_global == 0) ? 0u
                              : (uint32_t)per_tile_bucket_offset[tile_id_global - 1];
    uint32_t bbm = bucket_base;
    const uint32_t block_sz_const = tile_size * tile_size;

    S px = (S)j + 0.5f;
    S py = (S)i + 0.5f;
    int32_t pix_id = i * image_width + j;

    bool inside = (i < image_height && j < image_width);
    bool done = !inside;

    if (masks != nullptr && inside && !masks[tile_id]) {
        for (uint32_t k = 0; k < COLOR_DIM; ++k) {
            render_colors[pix_id * COLOR_DIM + k] =
                backgrounds == nullptr ? 0.0f : backgrounds[k];
        }
        return;
    }

    int32_t range_start = tile_offsets[tile_id];
    int32_t range_end =
        (camera_id == C - 1) && (tile_id == tile_width * tile_height - 1)
            ? n_isects
            : tile_offsets[tile_id + 1];
    const uint32_t block_size = block.size();
    uint32_t num_batches =
        (range_end - range_start + block_size - 1) / block_size;

    extern __shared__ int s[];
    int32_t *id_batch = (int32_t *)s;
    vec3<S> *xy_opacity_batch =
        reinterpret_cast<vec3<float> *>(&id_batch[block_size]);
    vec3<S> *conic_batch =
        reinterpret_cast<vec3<float> *>(&xy_opacity_batch[block_size]
        );

    // current visibility left to render
    // transmittance is gonna be used in the backward pass which requires a high
    // numerical precision so we use double for it. However double make bwd 1.5x
    // slower so we stick with float for now.
    S T = 1.0f;
    uint32_t cur_idx = 0;
    int32_t cur_depth_idx = -1;
    S max_vis = 0.0f;

    uint32_t tr = block.thread_rank();

    S pix_out[COLOR_DIM] = {0.f};
    for (uint32_t b = 0; b < num_batches; ++b) {
        if (__syncthreads_count(done) >= block_size) {
            break;
        }

        uint32_t batch_start = range_start + block_size * b;
        uint32_t idx = batch_start + tr;
        if (idx < range_end) {
            int32_t g = flatten_ids[idx];
            id_batch[tr] = g;
            const vec2<S> xy = means2d[g];
            const S opac = opacities[g];
            xy_opacity_batch[tr] = {xy.x, xy.y, opac};
            conic_batch[tr] = conics[g];
        }

        block.sync();

        uint32_t batch_size = min(block_size, range_end - batch_start);
        for (uint32_t t = 0; (t < batch_size) && !done; ++t) {
            if (((b * block_sz_const + t) & 31u) == 0u) {
                const size_t sb = (size_t)bbm * block_sz_const;
                sampled_T[sb + tr] = T;
                GSPLAT_PRAGMA_UNROLL
                for (uint32_t ch = 0; ch < COLOR_DIM; ++ch) {
                    sampled_ar[(size_t)bbm * COLOR_DIM * block_sz_const +
                               ch * block_sz_const + tr] = pix_out[ch];
                }
                ++bbm;
            }
            const vec3<S> conic = conic_batch[t];
            const vec3<S> xy_opac = xy_opacity_batch[t];
            const S opac = xy_opac.z;
            const vec2<S> delta = {xy_opac.x - px, xy_opac.y - py};
            const S sigma = 0.5f * (conic.x * delta.x * delta.x +
                                    conic.z * delta.y * delta.y) +
                            conic.y * delta.x * delta.y;
            S alpha = min(0.999f, opac * __expf(-sigma));
            if (sigma < 0.f || alpha < 1.f / 255.f) {
                continue;
            }

            const S next_T = T * (1.0f - alpha);
            if (next_T <= 1e-4) {
                done = true;
                break;
            }

            int32_t g = id_batch[t];
            const S vis = alpha * T;
            const S *c_ptr = colors + g * COLOR_DIM;
            GSPLAT_PRAGMA_UNROLL
            for (uint32_t k = 0; k < COLOR_DIM; ++k) {
                pix_out[k] += c_ptr[k] * vis;
            }
            cur_idx = batch_start + t;

            if (cur_depth_idx == -1 || T >= 0.7f) {
                cur_depth_idx = g;
            }

            is_used[g] = true;

            T = next_T;
        }
    }

    if (inside) {
        // Here T is the transmittance AFTER the last gaussian in this pixel.
        // We (should) store double precision as T would be used in backward
        // pass and it can be very small and causing large diff in gradients
        // with float32. However, double precision makes the backward pass 1.5x
        // slower so we stick with float for now.
        render_alphas[pix_id] = 1.0f - T;
        GSPLAT_PRAGMA_UNROLL
        for (uint32_t k = 0; k < COLOR_DIM; ++k) {
            render_colors[pix_id * COLOR_DIM + k] =
                backgrounds == nullptr ? pix_out[k]
                                       : (pix_out[k] + T * backgrounds[k]);
        }
        last_ids[pix_id] = static_cast<int32_t>(cur_idx);

        depth_idx[pix_id] = cur_depth_idx;
    }
    {
        const int32_t local = inside ? (int32_t)(cur_idx - (uint32_t)range_start) + 1 : 0;
        typedef cub::BlockReduce<int32_t, 16, cub::BLOCK_REDUCE_WARP_REDUCTIONS, 16> BR;
        __shared__ typename BR::TempStorage tmp;
        const int32_t mx = BR(tmp).Reduce(local, cub::Max());
        if (block.thread_rank() == 0) {
            max_contrib[tile_id_global] = mx;
        }
    }
}

template <uint32_t CDIM>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
call_kernel_with_dim(
    const torch::Tensor &means2d,
    const torch::Tensor &conics,
    const torch::Tensor &colors,
    const torch::Tensor &opacities,
    const at::optional<torch::Tensor> &backgrounds,
    const at::optional<torch::Tensor> &masks,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &flatten_ids,
    const torch::Tensor &per_tile_bucket_offset,
    const int64_t num_buckets
) {
    GSPLAT_DEVICE_GUARD(means2d);
    GSPLAT_CHECK_INPUT(means2d);
    GSPLAT_CHECK_INPUT(conics);
    GSPLAT_CHECK_INPUT(colors);
    GSPLAT_CHECK_INPUT(opacities);
    GSPLAT_CHECK_INPUT(tile_offsets);
    GSPLAT_CHECK_INPUT(flatten_ids);
    if (backgrounds.has_value()) {
        GSPLAT_CHECK_INPUT(backgrounds.value());
    }
    if (masks.has_value()) {
        GSPLAT_CHECK_INPUT(masks.value());
    }
    bool packed = means2d.dim() == 2;

    uint32_t C = tile_offsets.size(0);
    uint32_t N = packed ? 0 : means2d.size(1);
    uint32_t channels = colors.size(-1);
    uint32_t tile_height = tile_offsets.size(1);
    uint32_t tile_width = tile_offsets.size(2);
    uint32_t n_isects = flatten_ids.size(0);

    dim3 threads = {tile_size, tile_size, 1};
    dim3 blocks = {C, tile_height, tile_width};

    torch::Tensor renders = torch::empty(
        {C, image_height, image_width, channels},
        means2d.options().dtype(torch::kFloat)
    );
    torch::Tensor alphas = torch::empty(
        {C, image_height, image_width, 1},
        means2d.options().dtype(torch::kFloat)
    );
    torch::Tensor last_ids = torch::empty(
        {C, image_height, image_width}, means2d.options().dtype(torch::kInt)
    );
    torch::Tensor depth_idx = torch::empty(
        {C, image_height, image_width}, means2d.options().dtype(torch::kInt)
    );
    torch::Tensor is_used = torch::full(
        {C, N}, false, means2d.options().dtype(torch::kBool)
    );

    const uint32_t bsz = tile_size * tile_size;
    torch::Tensor sampled_T = torch::empty(
        {num_buckets, (int64_t)bsz}, means2d.options().dtype(torch::kFloat)
    );
    torch::Tensor sampled_ar = torch::empty(
        {num_buckets, (int64_t)channels, (int64_t)bsz},
        means2d.options().dtype(torch::kFloat)
    );
    torch::Tensor max_contrib = torch::zeros(
        {C, tile_height, tile_width}, means2d.options().dtype(torch::kInt)
    );

    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
    const uint32_t shared_mem =
        tile_size * tile_size *
        (sizeof(int32_t) + sizeof(vec3<float>) + sizeof(vec3<float>));

    if (cudaFuncSetAttribute(
            rasterize_to_pixels_fwd_fast_kernel<CDIM, float>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            shared_mem
        ) != cudaSuccess) {
        AT_ERROR(
            "Failed to set maximum shared memory size (requested ",
            shared_mem,
            " bytes), try lowering tile_size."
        );
    }
    rasterize_to_pixels_fwd_fast_kernel<CDIM, float>
        <<<blocks, threads, shared_mem, stream>>>(
            C,
            N,
            n_isects,
            packed,
            reinterpret_cast<vec2<float> *>(means2d.data_ptr<float>()),
            reinterpret_cast<vec3<float> *>(conics.data_ptr<float>()),
            colors.data_ptr<float>(),
            opacities.data_ptr<float>(),
            backgrounds.has_value() ? backgrounds.value().data_ptr<float>()
                                    : nullptr,
            masks.has_value() ? masks.value().data_ptr<bool>() : nullptr,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            tile_offsets.data_ptr<int32_t>(),
            flatten_ids.data_ptr<int32_t>(),
            renders.data_ptr<float>(),
            alphas.data_ptr<float>(),
            last_ids.data_ptr<int32_t>(),
            depth_idx.data_ptr<int32_t>(),
            is_used.data_ptr<bool>(),
            per_tile_bucket_offset.data_ptr<int32_t>(),
            sampled_T.data_ptr<float>(),
            sampled_ar.data_ptr<float>(),
            max_contrib.data_ptr<int32_t>()
        );

    return std::make_tuple(renders, alphas, last_ids, depth_idx, is_used,
                           sampled_T, sampled_ar, max_contrib);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
rasterize_to_pixels_fwd_fast_tensor(
    const torch::Tensor &means2d,
    const torch::Tensor &conics,
    const torch::Tensor &colors,
    const torch::Tensor &opacities,
    const at::optional<torch::Tensor> &backgrounds,
    const at::optional<torch::Tensor> &masks,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_size,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &flatten_ids,
    const torch::Tensor &per_tile_bucket_offset,
    const int64_t num_buckets
) {
    GSPLAT_CHECK_INPUT(colors);
    uint32_t channels = colors.size(-1);

#define __GS__CALL_(N)                                                         \
    case N:                                                                    \
        return call_kernel_with_dim<N>(                                        \
            means2d,                                                           \
            conics,                                                            \
            colors,                                                            \
            opacities,                                                         \
            backgrounds,                                                       \
            masks,                                                             \
            image_width,                                                       \
            image_height,                                                      \
            tile_size,                                                         \
            tile_offsets,                                                      \
            flatten_ids                                                        ,                     \
            per_tile_bucket_offset,  \
            num_buckets              \
        );

    switch (channels) {
        __GS__CALL_(1)
        __GS__CALL_(2)
        __GS__CALL_(3)
        __GS__CALL_(4)
        __GS__CALL_(5)
    default:
        AT_ERROR("Unsupported number of channels: ", channels);
    }
}

}
