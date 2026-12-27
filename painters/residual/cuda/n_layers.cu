#include "painters/cuda/n_layers.h"
#include "painters/methods/AuGS/cuda/l0_kind.h"
#include "painters/methods/DBS/cuda/l0_kind.h"
#include "painters/methods/MipSplatting/cuda/l0_kind.h"
#include "painters/methods/StudentSplattingScooping/cuda/l0_kind.h"
#include "n_layers.h"

torch::Tensor RasterizeNLayersCUDA(
    NLayersWorkspace& workspace,
    const torch::Tensor& background, const torch::Tensor& base_image,
    const std::string& l0_kind, const Tensors& l0, int sh_degree, float kernel_size,
    const std::vector<Tensors>& layers, const std::vector<int>& color_activation_type, float sigmoid_scale,
    const torch::Tensor& viewmatrix, const torch::Tensor& projmatrix, const torch::Tensor& campos,
    float tan_fovx, float tan_fovy, int image_height, int image_width) {
    auto render = [&](const auto& kind) {
        return n_layers::render(workspace, kind, background, base_image, l0, sh_degree, layers,
            color_activation_type, sigmoid_scale, viewmatrix, projmatrix, campos, tan_fovx, tan_fovy, image_height, image_width);
    };
    // one value a splat, after the five tensors that every kind has
    Tensors keep;
    auto values = [&](size_t i) {
        TORCH_CHECK(i < l0.size() && l0[i].numel() == l0[0].size(0), "N layers: bad tensors for L0 kind ", l0_kind);
        keep.push_back(l0[i].contiguous());
        return keep.back().data_ptr<float>();
    };
    if (l0_kind == "gaussian") return render(n_layers::Gaussian{});
    if (l0_kind == "augs") return render(n_layers::AuGSGaussian{});
    if (l0_kind == "beta") return render(n_layers::Beta{values(5)});
    if (l0_kind == "mip") return render(n_layers::MipGaussian{{}, kernel_size});
    if (l0_kind == "student_t") return render(n_layers::StudentT{values(5), values(6)});
    TORCH_CHECK(false, "N layers: unknown L0 kind ", l0_kind);
}
