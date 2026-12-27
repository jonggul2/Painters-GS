#pragma once

#include "painters/cuda/_torch_lite.cuh"
#include <cuda_runtime.h>
#include <vector>

using Tensors = std::vector<torch::Tensor>;

// buffers that the frames of a run share; they grow when a frame needs more
struct NLayersWorkspace {
    torch::Tensor slots, entries;
    uint32_t anchors = 0;  // visible anchors that fit
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;

    NLayersWorkspace() = default;
    NLayersWorkspace(const NLayersWorkspace&) = delete;
    ~NLayersWorkspace() {
        if (!stream) return;
        cudaEventDestroy(ready);
        cudaEventDestroy(done);
        cudaStreamDestroy(stream);
    }
};
