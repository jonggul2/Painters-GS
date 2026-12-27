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

// ResGS densifies by the sums of |gradient| too: z and w of dL_dmean2D
struct AbsGradient : BACKWARD::Gaussian
{
	using Mean2D = float4;
	struct Splat : Gaussian::Splat { float abs_x = 0.0f, abs_y = 0.0f; };

	__device__ void addMean(float dL_dx, float dL_dy, Splat& splat) const
	{
		splat.abs_x += fabsf(dL_dx);
		splat.abs_y += fabsf(dL_dy);
	}

	__device__ void store(int gaussian_idx, const Splat& splat, const float*, Mean2D* dL_dmean2D) const
	{
		atomicAdd(&dL_dmean2D[gaussian_idx].z, splat.abs_x);
		atomicAdd(&dL_dmean2D[gaussian_idx].w, splat.abs_y);
	}
};
