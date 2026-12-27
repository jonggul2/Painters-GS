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

#include <functional>
#include <tuple>

namespace CudaRasterizerFast
{
	std::tuple<int, int> forwardFast(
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
		const bool eval_mode);

	void backwardFast(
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
		char* image_buffer,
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
		bool debug);
}
