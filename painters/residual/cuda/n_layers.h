#pragma once

#include "painters/cuda/n_layers_workspace.h"

#include <string>

torch::Tensor RasterizeNLayersCUDA(
    NLayersWorkspace& workspace,
    const torch::Tensor& background, const torch::Tensor& base_image,
    const std::string& l0_kind, const Tensors& l0, int sh_degree, float kernel_size,
    const std::vector<Tensors>& layers, const std::vector<int>& color_activation_type, float sigmoid_scale,
    const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix, const torch::Tensor& campos,
    float tan_fovx, float tan_fovy, int image_height, int image_width);
