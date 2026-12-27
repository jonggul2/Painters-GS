#pragma once
#include <tuple>

namespace gsplat {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor>
rasterize_to_pixels_fwd_fast_tensor(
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
    const torch::Tensor &per_tile_bucket_offset,
    const int64_t num_buckets
);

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
);

}
