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

#include <cub/cub.cuh>  // before NUM_CHANNELS, a macro of config.h that cub uses as a name
#include <c10/cuda/CUDACachingAllocator.h>
#include "painters/cuda/tiles.h"

// memory outside of torch's allocator: what that one holds unused is given back before a second try
template <class Allocate>
static void allocateOrThrow(Allocate allocate)
{
	cudaError_t error = allocate();
	if (error == cudaErrorMemoryAllocation)
	{
		cudaGetLastError();  // or torch's next check of a launch reports it
		c10::cuda::CUDACachingAllocator::emptyCache();
		error = allocate();
	}
	TORCH_CHECK_WITH(OutOfMemoryError, error == cudaSuccess, "IBGS source textures: ", cudaGetErrorString(error));
}

// upstream's helpers are in no header; its kernels get our finite guard too
#define in_frustum in_frustum_guarded
// upstream checks none of its texture allocations; on a full card packRGBA would write to a null pointer
#define cudaMalloc(...) allocateOrThrow([&] { return (cudaMalloc)(__VA_ARGS__); })
#define cudaMalloc3DArray(...) allocateOrThrow([&] { return (cudaMalloc3DArray)(__VA_ARGS__); })
#include "cuda_rasterizer/rasterizer_impl.cu"
#undef cudaMalloc3DArray
#undef cudaMalloc
#undef in_frustum
#include "rasterizer_fast.h"
#include "forward_fast.h"
#include "backward_fast.h"
#include "painters/cuda/tile_passes.h"

std::tuple<int, int> CudaRasterizerFast::forwardFast(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	std::function<char* (size_t)> sampleBuffer,
	const int P, int D, int M,
	const float* background,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* colors_precomp,
	const float* opacities,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* all_map,
	const float* viewmatrix,
	const float* projmatrix,
	const float*  ref_to_src_list,
	const float* src_cam_pos,
	const float*  src_images,
	const float*  src_rendered_depths,
	const int nb_src_images,
	const int buffer_length,
	const float depth_error_threshold,
	const float* cam_pos,
	const float tan_fovx, float tan_fovy,
	const bool prefiltered,
	float* out_color,
	int* radii,
	float* out_normal_map,
	float* out_median_intersected_depth,
	float* out_cam_feat,
	float* out_warped_image,
	float* out_min_depth_diff,
	float* out_camera_ray,
	int* out_use_first_src_frame_mask,
	const bool render_geo,
	const bool render_depth_only,
	bool debug,
	const bool eval_mode)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	LayeredTextures layeredTextures = createLayeredTextures(
		width, height, nb_src_images,
		src_images,
		src_rendered_depths);

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);

	size_t img_chunk_size = required<ImageState>(width * height);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, width * height);

	if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	CHECK_CUDA(FORWARD::preprocessFast(
		P, D, M,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		shs,
		geomState.clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		radii,
		geomState.means2D,
		geomState.depths,
		geomState.cov3D,
		geomState.rgb,
		geomState.conic_opacity,
		tile_grid,
		geomState.tiles_touched,
		prefiltered,
		render_depth_only
	), debug)

	int num_rendered;
	BinningState binningState = sortIntoTiles(
		binningBuffer, P, tile_grid, geomState, imgState, GaussianCutoff{}, debug, num_rendered);

	Buckets buckets;
	if (!eval_mode)
		buckets = makeBuckets(sampleBuffer, tile_grid.x * tile_grid.y, imgState, debug);

	const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;
	CHECK_CUDA(FORWARD::renderFast(
		tile_grid, block,
		imgState.ranges,
		binningState.point_list,
		buckets.offsets, buckets.to_tile,
		buckets.sampled_T, buckets.sampled_ar,
		width, height,
		focal_x, focal_y,
		float(width*0.5f), float(height*0.5f),
		viewmatrix,
		ref_to_src_list,
		src_cam_pos,
		src_images,
		layeredTextures.color,
		src_rendered_depths,
		layeredTextures.depth,
		nb_src_images,
		buffer_length,
		depth_error_threshold,
		cam_pos,
		geomState.means2D,
		feature_ptr,
		all_map,
		geomState.conic_opacity,
		imgState.accum_alpha,
		imgState.n_contrib,
		buckets.max_contrib,
		buckets.pixel_colors,
		imgState.buffer_cache_sum_median_weight,
		imgState.buffer_cache_low_median_contributor,
		imgState.buffer_cache_high_median_contributor,
		imgState.valid_src_indices,
		imgState.valid_src_sum_median_weight,
		background,
		out_color,
		out_normal_map,
		out_median_intersected_depth,
		out_cam_feat,
		out_warped_image,
		out_min_depth_diff,
		out_camera_ray,
		out_use_first_src_frame_mask,
		render_geo,
		render_depth_only), debug)
	destroyLayeredTextures(layeredTextures);

	return std::make_tuple(num_rendered, buckets.count);
}

void CudaRasterizerFast::backwardFast(
	const int P, int D, int M, int R,
	const float* background,
	const float* normal_map_pixels,
	const float* intersected_depth_pixels,
	const float* warped_image_pixels,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* colors_precomp,
	const float* all_maps,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* ref_to_src_list,
	const float* src_cam_pos,
	const float* src_images,
	const float* src_rendered_depths,
	const int nb_src_images,
	const float* campos,
	const float tan_fovx, float tan_fovy,
	const int* radii,
	char* geom_buffer,
	char* binning_buffer,
	char* img_buffer,
	const int num_buckets,
	char* sample_buffer,
	const float* dL_dpix,
	const float* dL_dout_normal_map,
	const float* dL_dout_median_intersected_depth,
	const float* dL_dout_warped_image,
	float* dL_dmean2D,
	float* dL_dmean2D_abs,
	float* dL_dconic,
	float* dL_dopacity,
	float* dL_dcolor,
	float* dL_dmean3D,
	float* dL_dcov3D,
	float* dL_dsh,
	float* dL_dscale,
	float* dL_drot,
	float* dL_dall_map,
	const bool render_geo,
	bool debug)
{
	GeometryState geomState = GeometryState::fromChunk(geom_buffer, P);
	BinningState binningState = BinningState::fromChunk(binning_buffer, R);
	ImageState imgState = ImageState::fromChunk(img_buffer, width * height);
	SampleState sampleState = SampleState::fromChunk(sample_buffer, num_buckets);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	LayeredTextures layeredTextures = createLayeredTextures(
		width, height, nb_src_images,
		src_images,
		src_rendered_depths);

	const float* color_ptr = (colors_precomp != nullptr) ? colors_precomp : geomState.rgb;
	CHECK_CUDA(BACKWARD::renderFast(
		width, height, num_buckets,
		focal_x, focal_y,
		imgState.ranges,
		binningState.point_list,
		imgState.bucket_offsets,
		sampleState.bucket_to_tile,
		sampleState.T, sampleState.ar,
		background,
		geomState.means2D,
		geomState.conic_opacity,
		ref_to_src_list,
		layeredTextures.color,
		color_ptr,
		all_maps,
		intersected_depth_pixels,
		warped_image_pixels,
		imgState.accum_alpha,
		imgState.n_contrib,
		imgState.max_contrib,
		imgState.pixel_colors,
		imgState.buffer_cache_sum_median_weight,
		imgState.buffer_cache_low_median_contributor,
		imgState.buffer_cache_high_median_contributor,
		imgState.valid_src_indices,
		imgState.valid_src_sum_median_weight,
		dL_dpix,
		dL_dout_normal_map,
		dL_dout_median_intersected_depth,
		dL_dout_warped_image,
		(float3*)dL_dmean2D,
		(float3*)dL_dmean2D_abs,
		(float4*)dL_dconic,
		dL_dopacity,
		dL_dcolor,
		dL_dall_map,
		render_geo), debug)

	destroyLayeredTextures(layeredTextures);

	const float* cov3D_ptr = (cov3D_precomp != nullptr) ? cov3D_precomp : geomState.cov3D;
	CHECK_CUDA(BACKWARD::preprocess(P, D, M,
		(float3*)means3D,
		radii,
		shs,
		geomState.clamped,
		(glm::vec3*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		cov3D_ptr,
		viewmatrix,
		projmatrix,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		(glm::vec3*)campos,
		(float3*)dL_dmean2D,
		dL_dconic,
		(glm::vec3*)dL_dmean3D,
		dL_dcolor,
		dL_dcov3D,
		dL_dsh,
		(glm::vec3*)dL_dscale,
		(glm::vec4*)dL_drot), debug)
}
