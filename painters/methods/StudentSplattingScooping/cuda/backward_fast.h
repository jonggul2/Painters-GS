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

// Student's t instead of a Gaussian, with a gradient of its degree nu; a negative splat takes color away
struct StudentT : BACKWARD::Gaussian
{
	const float* __restrict__ nu_degree;
	const float* __restrict__ negative_value;
	float* __restrict__ dL_dnudegree;

	struct Splat : Gaussian::Splat { float nu_degree = 0.0f, negative_value = 0.0f, dL_dnudegree = 0.0f; };
	struct Falloff { float G, alpha, dG, base, pow_dG; };

	__device__ void load(int gaussian_idx, Splat& splat, float*) const
	{
		splat.nu_degree = nu_degree[gaussian_idx];
		splat.negative_value = negative_value[gaussian_idx];
	}

	__device__ bool falloff(const float4& con_o, const float2& d, const Splat& splat, Falloff& f) const
	{
		const float nu = splat.nu_degree;
		f.base = (con_o.x * d.x * d.x + con_o.z * d.y * d.y) + 2.0f * con_o.y * d.x * d.y;
		const float power = -(nu + 2.0f) / 2.0f;
		const float power2 = -(nu + 4.0f) / 2.0f;
		f.G = pow(1.0f + (1.0f / nu) * f.base, power);
		f.pow_dG = pow(1.0f + (1.0f / nu) * f.base, power2);
		f.dG = power * (1.0f / nu) * f.pow_dG;

		f.alpha = con_o.w * f.G * splat.negative_value;
		if (f.alpha >= 0.0f) f.alpha = min(0.99f, f.alpha);
		else f.alpha = max(-0.99f, f.alpha);
		return !(nu < 1.f) & !(f.base <= 0.0f) & !(f.alpha > -1.0f / 255.0f && f.alpha < 1.0f / 255.0f);
	}

	__device__ BACKWARD::Gradient gradient(const float4& con_o, const float2& d, const Falloff& f, float dL_dalpha, Splat& splat) const
	{
		const float nu = splat.nu_degree;
		const float dL_dG = con_o.w * dL_dalpha * splat.negative_value;
		const float gdx = f.dG * d.x;
		const float gdy = f.dG * d.y;
		const float dG_ddelx = 2.f * (gdx * con_o.x + gdy * con_o.y);
		const float dG_ddely = 2.f * (gdy * con_o.z + gdx * con_o.y);
		const float gdv = (nu + 2.0f) / 2.0f * (f.base / pow(nu, 2.0f)) * f.pow_dG;
		splat.dL_dnudegree += gdv * dL_dG;
		return {
			{dL_dG * dG_ddelx, dL_dG * dG_ddely},
			{gdx * d.x * dL_dG, gdx * d.y * dL_dG, 0.0f, gdy * d.y * dL_dG},
			f.G * dL_dalpha * splat.negative_value};
	}

	__device__ void store(int gaussian_idx, const Splat& splat, const float*, Mean2D*) const
	{
		atomicAdd(&dL_dnudegree[gaussian_idx], splat.dL_dnudegree);
	}
};
