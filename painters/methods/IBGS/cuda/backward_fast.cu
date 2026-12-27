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

#include "painters/cuda/backward_fast.h"
#include "backward_fast.h"

// IBGS renders the normals (the first of the plane parameters) beside the color, and keeps the sums of |gradient| apart.
// The forward render records the normals also when it does not render them.
template<bool RENDER_GEO>
struct Plane : BACKWARD::Gaussian
{
	static constexpr int OWN_CHANNELS = RENDER_GEO ? NUM_NORMAL_CHANNELS : 0;
	static constexpr int RECORDED_CHANNELS = NUM_CHANNELS + NUM_NORMAL_CHANNELS;

	const float* __restrict__ all_maps;
	const float* __restrict__ dL_dout_normal_maps;
	float3* __restrict__ dL_dmean2D_abs;
	float* __restrict__ dL_dall_map;

	struct Splat : Gaussian::Splat { float abs_x = 0.0f, abs_y = 0.0f; };

	__device__ void load(int gaussian_idx, Splat&, float* normal) const
	{
		for (int ch = 0; ch < OWN_CHANNELS; ++ch)
			normal[ch] = all_maps[gaussian_idx * NUM_PLANE_PARAMS + ch];
	}

	__device__ void loadPixel(uint32_t pix_id, int num_pixels, float* dL_dnormal) const
	{
		for (int ch = 0; ch < OWN_CHANNELS; ++ch)
			dL_dnormal[ch] = dL_dout_normal_maps[ch * num_pixels + pix_id];
	}

	__device__ void addMean(float dL_dx, float dL_dy, Splat& splat) const
	{
		splat.abs_x += fabs(dL_dx);
		splat.abs_y += fabs(dL_dy);
	}

	__device__ void store(int gaussian_idx, const Splat& splat, const float* dL_dnormal, Mean2D*) const
	{
		atomicAdd(&dL_dmean2D_abs[gaussian_idx].x, splat.abs_x);
		atomicAdd(&dL_dmean2D_abs[gaussian_idx].y, splat.abs_y);
		for (int ch = 0; ch < OWN_CHANNELS; ++ch)
			atomicAdd(&dL_dall_map[gaussian_idx * NUM_PLANE_PARAMS + ch], dL_dnormal[ch]);
	}
};

template<uint32_t PLANE_PARAMS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderGeoBackwardCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	float fx, float fy,
	const uint32_t* __restrict__ per_tile_bucket_offset,
	const float* __restrict__ sampled_T,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ conic_opacity,
	const float* __restrict__ ref_to_src_list,
	cudaTextureObject_t texColor,
	const float* __restrict__ all_maps,
	const float* __restrict__ intersected_depth_pixels,
	const float* __restrict__ warped_image_pixels,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ buffer_cache_sum_median_weight,
	const uint32_t* __restrict__ buffer_cache_low_median_contributor,
	const uint32_t* __restrict__ buffer_cache_high_median_contributor,
	const int* __restrict__ valid_src_indices,
	const float* __restrict__ valid_src_sum_median_weight,
	const float* __restrict__ dL_dout_median_intersected_depths,
	const float* __restrict__ dL_dout_warped_images,
	float3* __restrict__ dL_dmean2D,
	float3* __restrict__ dL_dmean2D_abs,
	float4* __restrict__ dL_dconic2D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dall_map)
{
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint32_t tile_id = block.group_index().y * horizontal_blocks + block.group_index().x;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	if (pix.x >= (uint32_t)W || pix.y >= (uint32_t)H)
		return;
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };
	const float cx = float(W * 0.5f);
	const float cy = float(H * 0.5f);
	const float2 ray = { (pixf.x - cx) / fx, (pixf.y - cy) / fy };
	const float ddelx_dx = 0.5 * W;
	const float ddely_dy = 0.5 * H;

	const int last_contributor = (int) n_contrib[pix_id];
	if (last_contributor == 0)
		return;

	const int min_median_contributor = (int) buffer_cache_low_median_contributor[pix_id];
	const int max_median_contributor = (int) buffer_cache_high_median_contributor[pix_id];
	if (max_median_contributor == 0)
		return;

	const uint2 range = ranges[tile_id];
	const int num_splats_in_tile = (int)(range.y - range.x);
	int c_lo = min_median_contributor - 1;
	if (c_lo < 0) c_lo = 0;
	int c_hi = max_median_contributor - 1;
	if (c_hi > last_contributor - 1) c_hi = last_contributor - 1;
	if (c_hi > num_splats_in_tile - 1) c_hi = num_splats_in_tile - 1;
	if (c_lo > c_hi)
		return;

	const float dL_dout_median_intersected_depth = dL_dout_median_intersected_depths[pix_id];
	const float sum_median_weight = buffer_cache_sum_median_weight[pix_id];
	const float median_depth_pixel = intersected_depth_pixels[pix_id];

	const uint32_t bbm = tile_id == 0 ? 0 : per_tile_bucket_offset[tile_id - 1];
	const uint32_t pixel_local = block.thread_rank();

	float T = 1.0f;
	const int walk_start = (c_lo / 32) * 32;
	for (int k = walk_start; k <= c_hi; ++k) {
		if ((k & 31) == 0) {
			T = sampled_T[((size_t) bbm + (size_t)(k / 32)) * BLOCK_SIZE + pixel_local];
		}

		const uint32_t gaussian_idx = point_list[range.x + k];
		const float2 xy = points_xy_image[gaussian_idx];
		const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
		const float4 con_o = conic_opacity[gaussian_idx];
		const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
		if (power > 0.0f) continue;
		const float G = exp(power);
		const float alpha = min(0.99f, con_o.w * G);
		if (alpha < 1.0f / 255.0f) continue;

		if (k >= c_lo) {
			const float dchannel_dcolor = alpha * T;
			const float3 normal_gauss = {all_maps[gaussian_idx * PLANE_PARAMS + 0], all_maps[gaussian_idx * PLANE_PARAMS + 1], all_maps[gaussian_idx * PLANE_PARAMS + 2]};
			const float distance_gauss = all_maps[gaussian_idx * PLANE_PARAMS + 4];
			const float tmp_gauss = (normal_gauss.x * ray.x + normal_gauss.y * ray.y + normal_gauss.z + 1.0e-8);
			const float tmp_gauss2 = distance_gauss / (tmp_gauss * tmp_gauss);
			const float intersected_depth = -distance_gauss / (normal_gauss.x * ray.x + normal_gauss.y * ray.y + normal_gauss.z + 1.0e-8);
			if (intersected_depth > 0.0f) {
				float dL_dalpha_geo = 0.0f;
				float dL_dall_map_temp[PLANE_PARAMS] = {0};

				float3 intersected_point = {(pixf.x - cx) * intersected_depth / fx, (pixf.y - cy) * intersected_depth / fy, intersected_depth};
				float dL_dmedian_intersected_depth_per_gauss = dL_dout_median_intersected_depth * dchannel_dcolor / (sum_median_weight);
				dL_dalpha_geo += T * dL_dout_median_intersected_depth * (intersected_depth - median_depth_pixel) / (sum_median_weight);

				for (int m = 0; m < M; m++) {
					const int src_idx = valid_src_indices[m * H * W + pix_id];
					if (src_idx == -1) break;
					const float* ref_to_src = &ref_to_src_list[src_idx * 16];
					float3 transformed_point = {ref_to_src[0] * intersected_point.x + ref_to_src[1] * intersected_point.y + ref_to_src[2] * intersected_point.z + ref_to_src[3],
												ref_to_src[4] * intersected_point.x + ref_to_src[5] * intersected_point.y + ref_to_src[6] * intersected_point.z + ref_to_src[7],
												ref_to_src[8] * intersected_point.x + ref_to_src[9] * intersected_point.y + ref_to_src[10] * intersected_point.z + ref_to_src[11]};

					float2 projected_point = {(transformed_point.x * fx / transformed_point.z) + cx, (transformed_point.y * fy / transformed_point.z) + cy};
					float3 warped_color_3 = {0, 0, 0};
					if (projected_point.x >= 0 && projected_point.x <= W-1 && projected_point.y >= 0 && projected_point.y <= H-1) {
						float4 texC = tex2DLayered<float4>(texColor,
															projected_point.x+0.5f,
															projected_point.y+0.5f,
															src_idx);
						warped_color_3 = make_float3(texC.x, texC.y, texC.z);

						const float warped_colors[3] = {warped_color_3.x, warped_color_3.y, warped_color_3.z};
						float dL_dmedian_warped_color_per_gauss[3];
						for (int n_i = 0; n_i < 3; n_i++) {
							dL_dmedian_warped_color_per_gauss[n_i] = dL_dout_warped_images[m*3*H*W+n_i*H*W+pix_id] * dchannel_dcolor / (valid_src_sum_median_weight[m*H*W+pix_id]);
							dL_dalpha_geo += T * dL_dout_warped_images[m*3*H*W+n_i*H*W+pix_id] * (warped_colors[n_i] - warped_image_pixels[m*3*H*W+n_i*H*W+pix_id]) / (valid_src_sum_median_weight[m*H*W+pix_id]);
						}

						float A_val = (pixf.x - cx) / fx;
						float B_val = (pixf.y - cy) / fy;
						float U = ref_to_src[0] * A_val + ref_to_src[1] * B_val + ref_to_src[2];
						float V = ref_to_src[4] * A_val + ref_to_src[5] * B_val + ref_to_src[6];
						float W_coeff = ref_to_src[8] * A_val + ref_to_src[9] * B_val + ref_to_src[10];
						float r0 = ref_to_src[3];
						float r1 = ref_to_src[7];
						float r2 = ref_to_src[11];
						float denom = (W_coeff * intersected_depth + r2);
						float dp_x_dd = fx * (U * r2 - W_coeff * r0) / (denom * denom);
						float dp_y_dd = fy * (V * r2 - W_coeff * r1) / (denom * denom);
						const float3 dL_dmedian_warped_color_per_gauss_3 = {dL_dmedian_warped_color_per_gauss[0], dL_dmedian_warped_color_per_gauss[1], dL_dmedian_warped_color_per_gauss[2]};

						float2 dL_dmedian_projected_point_per_gauss = bilinearInterpolateBackward(src_idx, texColor, projected_point, dL_dmedian_warped_color_per_gauss_3);

						float dL_dout_median_intersected_depth_from_color = dL_dmedian_projected_point_per_gauss.x * dp_x_dd + dL_dmedian_projected_point_per_gauss.y * dp_y_dd;
						dL_dmedian_intersected_depth_per_gauss += dL_dout_median_intersected_depth_from_color;
						dL_dall_map_temp[4] += (-dL_dmedian_intersected_depth_per_gauss / tmp_gauss);
						dL_dall_map_temp[0] += dL_dmedian_intersected_depth_per_gauss * tmp_gauss2 * ray.x;
						dL_dall_map_temp[1] += dL_dmedian_intersected_depth_per_gauss * tmp_gauss2 * ray.y;
						dL_dall_map_temp[2] += dL_dmedian_intersected_depth_per_gauss * tmp_gauss2;
					}
				}

				if (dL_dall_map_temp[0] != 0.0f || dL_dall_map_temp[1] != 0.0f ||
					dL_dall_map_temp[2] != 0.0f || dL_dall_map_temp[4] != 0.0f) {
					atomicAdd(&dL_dall_map[gaussian_idx * PLANE_PARAMS + 0], dL_dall_map_temp[0]);
					atomicAdd(&dL_dall_map[gaussian_idx * PLANE_PARAMS + 1], dL_dall_map_temp[1]);
					atomicAdd(&dL_dall_map[gaussian_idx * PLANE_PARAMS + 2], dL_dall_map_temp[2]);
					atomicAdd(&dL_dall_map[gaussian_idx * PLANE_PARAMS + 4], dL_dall_map_temp[4]);
				}

				if (dL_dalpha_geo != 0.0f) {
					const float dL_dG = con_o.w * dL_dalpha_geo;
					const float gdx = G * d.x;
					const float gdy = G * d.y;
					const float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
					const float dG_ddely = -gdy * con_o.z - gdx * con_o.y;
					const float tmp_x = dL_dG * dG_ddelx * ddelx_dx;
					const float tmp_y = dL_dG * dG_ddely * ddely_dy;

					atomicAdd(&dL_dmean2D[gaussian_idx].x, tmp_x);
					atomicAdd(&dL_dmean2D[gaussian_idx].y, tmp_y);
					atomicAdd(&dL_dmean2D_abs[gaussian_idx].x, fabs(tmp_x));
					atomicAdd(&dL_dmean2D_abs[gaussian_idx].y, fabs(tmp_y));

					atomicAdd(&dL_dconic2D[gaussian_idx].x, -0.5f * gdx * d.x * dL_dG);
					atomicAdd(&dL_dconic2D[gaussian_idx].y, -0.5f * gdx * d.y * dL_dG);
					atomicAdd(&dL_dconic2D[gaussian_idx].w, -0.5f * gdy * d.y * dL_dG);

					atomicAdd(&dL_dopacity[gaussian_idx], G * dL_dalpha_geo);
				}
			}
		}

		T *= (1.0f - alpha);
	}
}

void BACKWARD::renderFast(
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
	const bool render_geo)
{
	if (num_buckets <= 0) return;

	const auto renderPlane = [&](auto kind) {
		renderFast(
			ranges,
			point_list,
			W, H, num_buckets,
			per_tile_bucket_offset,
			bucket_to_tile,
			sampled_T, sampled_ar,
			bg_color,
			means2D,
			conic_opacity,
			colors,
			final_Ts,
			n_contrib,
			max_contrib,
			pixel_colors,
			dL_dpixels,
			dL_dmean2D,
			dL_dconic2D,
			dL_dopacity,
			dL_dcolors,
			kind);
	};
	if (render_geo)
		renderPlane(Plane<true>{{}, all_maps, dL_dout_normal_map, dL_dmean2D_abs, dL_dall_map});
	else
		renderPlane(Plane<false>{{}, all_maps, dL_dout_normal_map, dL_dmean2D_abs, dL_dall_map});

	if (render_geo) {
		const dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
		const dim3 block(BLOCK_X, BLOCK_Y, 1);
		renderGeoBackwardCUDA<NUM_PLANE_PARAMS> <<<tile_grid, block>>>(
			ranges,
			point_list,
			W, H,
			fx, fy,
			per_tile_bucket_offset,
			sampled_T,
			means2D,
			conic_opacity,
			ref_to_src_list,
			texColor,
			all_maps,
			intersected_depth_pixels,
			warped_image_pixels,
			n_contrib,
			buffer_cache_sum_median_weight,
			buffer_cache_low_median_contributor,
			buffer_cache_high_median_contributor,
			valid_src_indices,
			valid_src_sum_median_weight,
			dL_dout_median_intersected_depth,
			dL_dout_warped_image,
			dL_dmean2D,
			dL_dmean2D_abs,
			dL_dconic2D,
			dL_dopacity,
			dL_dall_map);
	}
}
