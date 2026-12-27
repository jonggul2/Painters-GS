// upstream's dispatcher compiles 19 channel counts; the macro turns it off, ours below has 1-5
#include "submodules/gsplat/cuda/csrc/bindings.h"
#define rasterize_to_pixels_bwd_tensor \
    unused_bwd(); \
    template <typename = void> std::tuple< torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> \
    all_channels_bwd
#include "submodules/gsplat/cuda/csrc/rasterize_to_pixels_bwd.cu"
#undef rasterize_to_pixels_bwd_tensor
#undef __GS__CALL_

namespace gsplat {

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
rasterize_to_pixels_bwd_tensor(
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
    const torch::Tensor &render_alphas,
    const torch::Tensor &last_ids,
    const torch::Tensor &v_render_colors,
    const torch::Tensor &v_render_alphas,
    bool absgrad
) {

    GSPLAT_CHECK_INPUT(colors);
    uint32_t COLOR_DIM = colors.size(-1);

#define __GS__CALL_(N)                                                         \
    case N:                                                                    \
        return call_kernel_with_dim<N>(                                        \
            means2d,                                                           \
            conics,                                                            \
            colors,                                                            \
            opacities,                                                         \
            betas,                                                             \
            backgrounds,                                                       \
            masks,                                                             \
            image_width,                                                       \
            image_height,                                                      \
            tile_size,                                                         \
            tile_offsets,                                                      \
            flatten_ids,                                                       \
            render_alphas,                                                     \
            last_ids,                                                          \
            v_render_colors,                                                   \
            v_render_alphas,                                                   \
            absgrad                                                            \
        );

    switch (COLOR_DIM) {
        __GS__CALL_(1)
        __GS__CALL_(2)
        __GS__CALL_(3)
        __GS__CALL_(4)
        __GS__CALL_(5)
    default:
        AT_ERROR("Unsupported number of channels: ", COLOR_DIM);
    }
}

}
