// found before torch's own header, which parses all of torch
#pragma once
#ifndef __CUDACC__
#include <torch/csrc/utils/pybind.h>
#endif
#include "painters/cuda/_torch_lite.cuh"

namespace torch {
constexpr auto kInt32 = at::kInt;
constexpr auto kInt64 = at::kLong;
constexpr auto kFloat32 = at::kFloat;
}
