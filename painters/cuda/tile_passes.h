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

// The passes between the projection and the render, the same for all methods.
// Include it after the original's rasterizer_impl.cu, whose kernels and CHECK_CUDA it uses.

#include "painters/cuda/fast_state.h"
#include "painters/cuda/tiles.h"

namespace CudaRasterizerFast
{

// where alpha falls to 1/255; a method with another falloff gives its own
struct GaussianCutoff
{
	__device__ float operator()(uint32_t, float opacity) const { return alphaCutoff(opacity); }
};

template<class Cutoff>
__global__ void duplicateWithKeysFast(
	int P,
	const float2* points_xy,
	const float* depths,
	const uint32_t* offsets,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	const float4* conic_opacity,
	const uint32_t* tiles_touched,
	dim3 grid,
	const Cutoff cutoff)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	if (tiles_touched[idx] > 0)
	{
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		const float4 con_o = conic_opacity[idx];

		duplicateToTilesTouched(
			points_xy[idx], con_o, cutoff(idx, con_o.w), grid,
			idx, off, depths[idx],
			gaussian_keys_unsorted,
			gaussian_values_unsorted);
	}
}

// as in the original's forward(): the splats of every tile in depth order, and their ranges in imgState.ranges
template<class Cutoff>
BinningState sortIntoTiles(
	const std::function<char* (size_t)>& binningBuffer,
	int P, dim3 tile_grid,
	GeometryState& geomState,
	ImageState& imgState,
	const Cutoff cutoff,
	bool debug,
	int& num_rendered)
{
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	duplicateWithKeysFast << <(P + 255) / 256, 256 >> > (
		P,
		geomState.means2D,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		geomState.conic_opacity,
		geomState.tiles_touched,
		tile_grid,
		cutoff);
	CHECK_CUDA(, debug)

	int bit = getHigherMsb(tile_grid.x * tile_grid.y);

	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug);

	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			imgState.ranges);
	CHECK_CUDA(, debug)

	return binningState;
}

// for each tile, the number of buckets, one of 32 splats for each warp of the backward render
__global__ void perTileBucketCount(int L, const uint2* ranges, uint32_t* bucketCount)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= L)
		return;
	uint2 range = ranges[idx];
	int num_splats = range.y - range.x;
	int num_buckets = (num_splats + 31) / 32;
	bucketCount[idx] = (uint32_t)num_buckets;
}

// what the forward render records for the backward one; in eval all null, nothing is recorded
struct Buckets
{
	int count = 0;
	uint32_t* offsets = nullptr;
	uint32_t* to_tile = nullptr;
	float* sampled_T = nullptr;
	float* sampled_ar = nullptr;
	uint32_t* max_contrib = nullptr;
	float* pixel_colors = nullptr;
};

inline Buckets makeBuckets(
	const std::function<char* (size_t)>& sampleBuffer,
	int num_tiles,
	ImageState& imgState,
	bool debug)
{
	perTileBucketCount << <(num_tiles + 255) / 256, 256 >> > (
		num_tiles, imgState.ranges, imgState.bucket_count);
	CHECK_CUDA(, debug)

	CHECK_CUDA(cub::DeviceScan::InclusiveSum(
		imgState.bucket_count_scanning_space,
		imgState.bucket_count_scan_size,
		imgState.bucket_count,
		imgState.bucket_offsets,
		num_tiles), debug)

	unsigned int bucket_sum = 0;
	if (num_tiles > 0)
	{
		CHECK_CUDA(cudaMemcpy(&bucket_sum, imgState.bucket_offsets + num_tiles - 1,
			sizeof(unsigned int), cudaMemcpyDeviceToHost), debug);
	}

	size_t sample_chunk_size = required<SampleState>(bucket_sum);
	char* sample_chunkptr = sampleBuffer(sample_chunk_size);
	SampleState sampleState = SampleState::fromChunk(sample_chunkptr, bucket_sum);

	return {(int)bucket_sum, imgState.bucket_offsets, sampleState.bucket_to_tile, sampleState.T, sampleState.ar,
		imgState.max_contrib, imgState.pixel_colors};
}

}
