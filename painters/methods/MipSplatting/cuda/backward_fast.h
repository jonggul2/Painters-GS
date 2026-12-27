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

#include "painters/cuda/backward_fast.h"

// Mip-Splatting samples a pixel at an offset, and densifies by the sum of |gradient| too: z of dL_dmean2D
struct MipGaussian : BACKWARD::Gaussian
{
	const float2* __restrict__ subpixel_offset;
	struct Splat : Gaussian::Splat { float abs = 0.0f; };

	__device__ void shift(uint32_t pix_id, float2& pixf) const
	{
		pixf.x += subpixel_offset[pix_id].x;
		pixf.y += subpixel_offset[pix_id].y;
	}

	__device__ void addMean(float dL_dx, float dL_dy, Splat& splat) const
	{
		splat.abs += fabsf(dL_dx) + fabsf(dL_dy);
	}

	__device__ void store(int gaussian_idx, const Splat& splat, const float*, Mean2D* dL_dmean2D) const
	{
		atomicAdd(&dL_dmean2D[gaussian_idx].z, splat.abs);
	}
};
