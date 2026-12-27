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
// Per-Gaussian backward strategy adapted from Taming-3DGS (MIT, painters/cuda/LICENSE_TAMING_3DGS.md).

#pragma once

// One backward render for all methods; what a method changes is in its Kind, a struct derived from BACKWARD::Gaussian.
// A warp takes a bucket, 32 neighbors in the list of a tile, and starts from what the forward render recorded before it.

// also defines the original's BACKWARD::preprocess, which every method keeps
#include "cuda_rasterizer/backward.cu"

namespace BACKWARD
{

// gradients of one splat at one pixel
struct Gradient
{
	float2 mean;   // in pixels
	float4 conic;  // z unused, as in dL_dconic2D
	float opacity;
};

// the splat of 3DGS, MCMC and Scaffold-GS
struct Gaussian
{
	using Mean2D = float3;                                  // element of dL_dmean2D
	static constexpr int OWN_CHANNELS = 0;                  // the method blends them as it does the color
	static constexpr int RECORDED_CHANNELS = NUM_CHANNELS;  // per pixel, by the forward render

	struct Splat {};  // what the method adds to a splat: its values, and sums over the pixels
	struct Falloff { float G, alpha; };

	__device__ void load(int gaussian_idx, Splat& splat, float* channels) const {}
	__device__ void loadPixel(uint32_t pix_id, int num_pixels, float* dL_dchannels) const {}
	__device__ void shift(uint32_t pix_id, float2& pixf) const {}

	// d: from the pixel to the center. False: the splat is not drawn there
	__device__ bool falloff(const float4& con_o, const float2& d, const Splat& splat, Falloff& f) const
	{
		const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
		f.G = exp(power);
		f.alpha = min(0.99f, con_o.w * f.G);
		// no early return: the loop then has one branch, not two
		return !(power > 0.0f) & !(f.alpha < 1.0f / 255.0f);
	}

	__device__ Gradient gradient(const float4& con_o, const float2& d, const Falloff& f, float dL_dalpha, Splat& splat) const
	{
		const float dL_dG = con_o.w * dL_dalpha;
		const float gdx = f.G * d.x;
		const float gdy = f.G * d.y;
		const float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
		const float dG_ddely = -gdy * con_o.z - gdx * con_o.y;
		return {
			{dL_dG * dG_ddelx, dL_dG * dG_ddely},
			{-0.5f * gdx * d.x * dL_dG, -0.5f * gdx * d.y * dL_dG, 0.0f, -0.5f * gdy * d.y * dL_dG},
			f.G * dL_dalpha};
	}

	__device__ void addMean(float dL_dx, float dL_dy, Splat& splat) const {}
	__device__ void store(int gaussian_idx, const Splat& splat, const float* dL_dchannels, Mean2D* dL_dmean2D) const {}
};

template<uint32_t C, class Kind>
__global__ void
renderFastCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H, int num_buckets,
	const uint32_t* __restrict__ per_tile_bucket_offset,
	const uint32_t* __restrict__ bucket_to_tile,
	const float* __restrict__ sampled_T, const float* __restrict__ sampled_ar,
	const float* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ conic_opacity,
	const float* __restrict__ colors,
	const float* __restrict__ final_Ts,
	const uint32_t* __restrict__ n_contrib,
	const uint32_t* __restrict__ max_contrib,
	const float* __restrict__ pixel_colors,
	const float* __restrict__ dL_dpixels,
	typename Kind::Mean2D* __restrict__ dL_dmean2D,
	float4* __restrict__ dL_dconic2D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dcolors,
	const Kind kind)
{
	constexpr uint32_t CHANNELS = C + Kind::OWN_CHANNELS;

	auto block = cg::this_thread_block();
	auto my_warp = cg::tiled_partition<32>(block);
	uint32_t global_bucket_idx = block.group_index().x * my_warp.meta_group_size() + my_warp.meta_group_rank();
	bool valid_bucket = global_bucket_idx < (uint32_t) num_buckets;
	if (!valid_bucket) return;

	bool valid_splat = false;

	uint32_t tile_id, bbm;
	uint2 range;
	int num_splats_in_tile, bucket_idx_in_tile;
	int splat_idx_in_tile, splat_idx_global;

	tile_id = bucket_to_tile[global_bucket_idx];
	range = ranges[tile_id];
	num_splats_in_tile = range.y - range.x;
	bbm = tile_id == 0 ? 0 : per_tile_bucket_offset[tile_id - 1];
	bucket_idx_in_tile = global_bucket_idx - bbm;
	splat_idx_in_tile = bucket_idx_in_tile * 32 + my_warp.thread_rank();
	splat_idx_global = range.x + splat_idx_in_tile;
	valid_splat = (splat_idx_in_tile < num_splats_in_tile);

	if (bucket_idx_in_tile * 32 >= max_contrib[tile_id]) {
		return;
	}

	int gaussian_idx = 0;
	float2 xy = {0.0f, 0.0f};
	float4 con_o = {0.0f, 0.0f, 0.0f, 0.0f};
	float c[CHANNELS] = {0.0f};
	typename Kind::Splat splat;
	if (valid_splat) {
		gaussian_idx = point_list[splat_idx_global];
		xy = points_xy_image[gaussian_idx];
		con_o = conic_opacity[gaussian_idx];
		for (int ch = 0; ch < C; ++ch)
			c[ch] = colors[gaussian_idx * C + ch];
		kind.load(gaussian_idx, splat, c + C);
	}

	float Register_dL_dmean2D_x = 0.0f;
	float Register_dL_dmean2D_y = 0.0f;
	float Register_dL_dconic2D_x = 0.0f;
	float Register_dL_dconic2D_y = 0.0f;
	float Register_dL_dconic2D_w = 0.0f;
	float Register_dL_dopacity = 0.0f;
	float Register_dL_dcolors[CHANNELS] = {0.0f};

	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 tile = {tile_id % horizontal_blocks, tile_id / horizontal_blocks};
	const uint2 pix_min = {tile.x * BLOCK_X, tile.y * BLOCK_Y};

	float T;
	float T_final;
	float last_contributor;
	float ar[CHANNELS];
	float dL_dpixel[CHANNELS];
	const float ddelx_dx = 0.5 * W;
	const float ddely_dy = 0.5 * H;

	__shared__ float Shared_sampled_ar[32 * CHANNELS + 1];
	sampled_ar += (size_t) global_bucket_idx * BLOCK_SIZE * Kind::RECORDED_CHANNELS;
	__shared__ float Shared_pixels[32 * CHANNELS];

	#pragma unroll
	for (int i = 0; i < BLOCK_SIZE + 31; ++i) {
		if (i % 32 == 0 && i < BLOCK_SIZE) {
			for (int ch = 0; ch < CHANNELS; ++ch) {
				int shift = BLOCK_SIZE * ch + i + block.thread_rank();
				Shared_sampled_ar[ch * 32 + block.thread_rank()] = sampled_ar[shift];
			}
			const uint32_t local_id = i + block.thread_rank();
			const uint2 pix = {pix_min.x + local_id % BLOCK_X, pix_min.y + local_id / BLOCK_X};
			const bool _valid = (pix.x < (uint32_t)W) && (pix.y < (uint32_t)H);
			const uint32_t id = _valid ? (W * pix.y + pix.x) : 0u;
			for (int ch = 0; ch < CHANNELS; ++ch) {
				Shared_pixels[ch * 32 + block.thread_rank()] = _valid ? pixel_colors[ch * H * W + id] : 0.0f;
			}
			block.sync();
		}

		T = my_warp.shfl_up(T, 1);
		last_contributor = my_warp.shfl_up(last_contributor, 1);
		T_final = my_warp.shfl_up(T_final, 1);
		for (int ch = 0; ch < CHANNELS; ++ch) {
			ar[ch] = my_warp.shfl_up(ar[ch], 1);
			dL_dpixel[ch] = my_warp.shfl_up(dL_dpixel[ch], 1);
		}

		int idx = i - my_warp.thread_rank();
		const uint2 pix = {pix_min.x + idx % BLOCK_X, pix_min.y + idx / BLOCK_X};
		const uint32_t pix_id = W * pix.y + pix.x;
		float2 pixf = {(float) pix.x, (float) pix.y};
		bool valid_pixel = pix.x < W && pix.y < H;
		if (valid_pixel)
			kind.shift(pix_id, pixf);

		if (valid_splat && valid_pixel && my_warp.thread_rank() == 0 && idx < BLOCK_SIZE) {
			T = sampled_T[(size_t) global_bucket_idx * BLOCK_SIZE + idx];
			int ii = i % 32;
			for (int ch = 0; ch < CHANNELS; ++ch)
				ar[ch] = -Shared_pixels[ch * 32 + ii] + Shared_sampled_ar[ch * 32 + ii];
			T_final = final_Ts[pix_id];
			last_contributor = n_contrib[pix_id];
			for (int ch = 0; ch < C; ++ch) {
				dL_dpixel[ch] = dL_dpixels[ch * H * W + pix_id];
			}
			kind.loadPixel(pix_id, H * W, dL_dpixel + C);
		}

		if (valid_splat && valid_pixel && 0 <= idx && idx < BLOCK_SIZE) {
			if (splat_idx_in_tile >= last_contributor) continue;

			const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			typename Kind::Falloff falloff;
			if (!kind.falloff(con_o, d, splat, falloff)) continue;
			const float alpha = falloff.alpha;
			const float dchannel_dcolor = alpha * T;
			const float one_minus_alpha_reci = 1.0f / (1.0f - alpha);

			float dL_dalpha = 0.0f;
			for (int ch = 0; ch < CHANNELS; ++ch) {
				ar[ch] += dchannel_dcolor * c[ch];
				const float &dL_dchannel = dL_dpixel[ch];
				Register_dL_dcolors[ch] += dchannel_dcolor * dL_dchannel;
				dL_dalpha += (c[ch] * T + one_minus_alpha_reci * ar[ch]) * dL_dchannel;
			}
			float bg_dot_dpixel = 0.0f;
			for (int ch = 0; ch < C; ++ch) {
				bg_dot_dpixel += bg_color[ch] * dL_dpixel[ch];
			}
			dL_dalpha += (-T_final * one_minus_alpha_reci) * bg_dot_dpixel;
			T *= (1.0f - alpha);

			const Gradient gradient = kind.gradient(con_o, d, falloff, dL_dalpha, splat);
			const float dL_dx = gradient.mean.x * ddelx_dx;
			const float dL_dy = gradient.mean.y * ddely_dy;
			Register_dL_dmean2D_x += dL_dx;
			Register_dL_dmean2D_y += dL_dy;
			kind.addMean(dL_dx, dL_dy, splat);
			Register_dL_dconic2D_x += gradient.conic.x;
			Register_dL_dconic2D_y += gradient.conic.y;
			Register_dL_dconic2D_w += gradient.conic.w;
			Register_dL_dopacity += gradient.opacity;
		}
	}

	if (valid_splat) {
		atomicAdd(&dL_dmean2D[gaussian_idx].x, Register_dL_dmean2D_x);
		atomicAdd(&dL_dmean2D[gaussian_idx].y, Register_dL_dmean2D_y);
		atomicAdd(&dL_dconic2D[gaussian_idx].x, Register_dL_dconic2D_x);
		atomicAdd(&dL_dconic2D[gaussian_idx].y, Register_dL_dconic2D_y);
		atomicAdd(&dL_dconic2D[gaussian_idx].w, Register_dL_dconic2D_w);
		atomicAdd(&dL_dopacity[gaussian_idx], Register_dL_dopacity);
		for (int ch = 0; ch < C; ++ch) {
			atomicAdd(&dL_dcolors[gaussian_idx * C + ch], Register_dL_dcolors[ch]);
		}
		kind.store(gaussian_idx, splat, Register_dL_dcolors + C, dL_dmean2D);
	}
}

template<class Kind>
void renderFast(
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H, int num_buckets,
	const uint32_t* per_tile_bucket_offset,
	const uint32_t* bucket_to_tile,
	const float* sampled_T, const float* sampled_ar,
	const float* bg_color,
	const float2* means2D,
	const float4* conic_opacity,
	const float* colors,
	const float* final_Ts,
	const uint32_t* n_contrib,
	const uint32_t* max_contrib,
	const float* pixel_colors,
	const float* dL_dpixels,
	typename Kind::Mean2D* dL_dmean2D,
	float4* dL_dconic2D,
	float* dL_dopacity,
	float* dL_dcolors,
	const Kind kind)
{
	if (num_buckets <= 0) return;
	renderFastCUDA<NUM_CHANNELS, Kind> <<<num_buckets, 32>>>(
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
}

}
