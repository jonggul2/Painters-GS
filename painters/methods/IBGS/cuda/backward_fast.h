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

#pragma once

#include "cuda_rasterizer/backward.h"

namespace BACKWARD
{
	void renderFast(
		int W, int H, int num_buckets,
		float fx, float fy,
		const uint2* ranges,
		const uint32_t* point_list,
		const uint32_t* per_tile_bucket_offset,
		const uint32_t* bucket_to_tile,
		const float* sampled_T, const float* sampled_ar,
		const float* bg_color,
		const float2* means2D,
		const float4* conic_opacity,
		const float* ref_to_src_list,
		cudaTextureObject_t texColor,
		const float* colors,
		const float* all_maps,
		const float* intersected_depth_pixels,
		const float* warped_image_pixels,
		const float* final_Ts,
		const uint32_t* n_contrib,
		const uint32_t* max_contrib,
		const float* pixel_colors,
		const float* buffer_cache_sum_median_weight,
		const uint32_t* buffer_cache_low_median_contributor,
		const uint32_t* buffer_cache_high_median_contributor,
		const int* valid_src_indices,
		const float* valid_src_sum_median_weight,
		const float* dL_dpixels,
		const float* dL_dout_normal_map,
		const float* dL_dout_median_intersected_depth,
		const float* dL_dout_warped_image,
		float3* dL_dmean2D,
		float3* dL_dmean2D_abs,
		float4* dL_dconic2D,
		float* dL_dopacity,
		float* dL_dcolors,
		float* dL_dall_map,
		const bool render_geo);
}
