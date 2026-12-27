#include <torch/python.h>
#include "submodules/gsplat/gsplat/cuda/csrc/bindings.h"
#include "gsplat_fast.h"
#include "painters/cuda/gsplat_accutile.h"

// this module stands in for upstream's _backend.py, which has the attribute _C
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("_C") = m;

    py::enum_<gsplat::CameraModelType>(m, "CameraModelType")
        .value("PINHOLE", gsplat::CameraModelType::PINHOLE)
        .value("ORTHO", gsplat::CameraModelType::ORTHO)
        .value("FISHEYE", gsplat::CameraModelType::FISHEYE)
        .export_values();

    m.def("compute_sh_fwd", &gsplat::compute_sh_fwd_tensor);
    m.def("compute_sh_bwd", &gsplat::compute_sh_bwd_tensor);

    m.def(
        "fully_fused_projection_fwd", &gsplat::fully_fused_projection_fwd_tensor
    );
    m.def(
        "fully_fused_projection_bwd", &gsplat::fully_fused_projection_bwd_tensor
    );

    m.def("isect_tiles", &gsplat::isect_tiles_tensor);
    m.def("isect_tiles_accutile", &gsplat::isect_tiles_accutile_tensor);
    m.def("isect_offset_encode", &gsplat::isect_offset_encode_tensor);

    m.def("rasterize_to_pixels_fwd", &gsplat::rasterize_to_pixels_fwd_tensor);
    m.def("rasterize_to_pixels_bwd", &gsplat::rasterize_to_pixels_bwd_tensor);
    m.def("rasterize_to_pixels_fwd_fast", &gsplat::rasterize_to_pixels_fwd_fast_tensor);
    m.def("rasterize_to_pixels_bwd_fast", &gsplat::rasterize_to_pixels_bwd_fast_tensor);
}
