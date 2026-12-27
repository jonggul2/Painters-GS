/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <torch/python.h>
#include "rasterize_points_fast.h"
#include "n_layers.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);

  m.def("rasterize_gaussians_fast", &RasterizeGaussiansFastCUDA);
  m.def("rasterize_gaussians_fast_backward", &RasterizeGaussiansFastBackwardCUDA);
  m.def("rasterize_aussians_filter", &RasterizeGaussiansfilterCUDA);
  m.def("mark_visible", &markVisible);
  py::class_<NLayersWorkspace>(m, "NLayersWorkspace").def(py::init<>());
  m.def("rasterize_n_layers", &RasterizeNLayersCUDA);
}
