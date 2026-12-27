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
// Buckets of the per-Gaussian backward strategy adapted from Taming-3DGS (MIT, painters/cuda/LICENSE_TAMING_3DGS.md).

#pragma once

#include "cuda_rasterizer/rasterizer_impl.h"
#include <cub/cub.cuh>

namespace CudaRasterizerFast
{
	using CudaRasterizer::BinningState;
	using CudaRasterizer::GeometryState;
	using CudaRasterizer::obtain;
	using CudaRasterizer::required;

	// what the forward render records per pixel for the backward one
#ifdef NUM_NORMAL_CHANNELS
	constexpr int RECORDED_CHANNELS = NUM_CHANNELS + NUM_NORMAL_CHANNELS;
#else
	constexpr int RECORDED_CHANNELS = NUM_CHANNELS;
#endif

	struct ImageState : CudaRasterizer::ImageState
	{
		uint32_t* bucket_count;
		uint32_t* bucket_offsets;
		size_t bucket_count_scan_size;
		char* bucket_count_scanning_space;
		uint32_t* max_contrib;
		float* pixel_colors;

		static ImageState fromChunk(char*& chunk, size_t N);
	};

	struct SampleState
	{
		uint32_t* bucket_to_tile;
		float* T;
		float* ar;
		static SampleState fromChunk(char*& chunk, size_t C);
	};

}

CudaRasterizerFast::ImageState CudaRasterizerFast::ImageState::fromChunk(char*& chunk, size_t N)
{
	ImageState img;
	static_cast<CudaRasterizer::ImageState&>(img) = CudaRasterizer::ImageState::fromChunk(chunk, N);
	obtain(chunk, img.bucket_count, N, 128);
	obtain(chunk, img.bucket_offsets, N, 128);
	cub::DeviceScan::InclusiveSum(nullptr, img.bucket_count_scan_size, img.bucket_count, img.bucket_count, N);
	obtain(chunk, img.bucket_count_scanning_space, img.bucket_count_scan_size, 128);
	obtain(chunk, img.max_contrib, N, 128);
	obtain(chunk, img.pixel_colors, N * RECORDED_CHANNELS, 128);
	return img;
}

CudaRasterizerFast::SampleState CudaRasterizerFast::SampleState::fromChunk(char*& chunk, size_t C)
{
	SampleState sample;
	obtain(chunk, sample.bucket_to_tile, C, 128);
	obtain(chunk, sample.T, C * BLOCK_SIZE, 128);
	obtain(chunk, sample.ar, RECORDED_CHANNELS * C * BLOCK_SIZE, 128);
	return sample;
}
