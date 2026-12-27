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

#include "painters/cuda/tiles.h"

// squared distance at which |alpha| falls to 1/255, 0 when it never reaches it
__device__ inline float studentCutoff(const float nu_degree, const float negative_value, const float opacity)
{
    if (nu_degree < 1.0f) {
        return 0;
    }

    float opnu = fabsf(opacity * negative_value) * 255.0f;
    if (opnu <= 1.0f) {
        return 0;
    }
    return nu_degree * (powf(opnu, 2.0f / (nu_degree + 2.0f)) - 1.0f);
}

// radius of a splat in standard deviations
__device__ inline float studentRadius(const float nu_degree)
{
	float empirical = 3.0f;
	int vv = floor(nu_degree);
	switch (vv) {
		case 1: empirical = (63.657 - 9.925) * (nu_degree - vv) + 9.925; break;
		case 2: empirical = (9.925 - 5.841) * (nu_degree - vv) + 5.841; break;
		case 3: empirical = (5.841 - 4.604) * (nu_degree - vv) + 4.604; break;
		case 4: empirical = (4.604 - 4.032) * (nu_degree - vv) + 4.032; break;
		case 5: empirical = (4.032 - 3.707) * (nu_degree - vv) + 3.707; break;
		case 6: empirical = (3.707 - 3.499) * (nu_degree - vv) + 3.499; break;
		case 7: empirical = (3.499 - 3.355) * (nu_degree - vv) + 3.355; break;
		case 8: empirical = (3.355 - 3.250) * (nu_degree - vv) + 3.250; break;
		case 9: empirical = (3.250 - 3.169) * (nu_degree - vv) + 3.169; break;
		case 10: empirical = (3.169 - 3.106) * (nu_degree - vv) + 3.106; break;
		case 11: empirical = (3.106 - 3.055) * (nu_degree - vv) + 3.055; break;
		case 12: empirical = (3.055 - 3.012) * (nu_degree - vv) + 3.012; break;
		default: empirical = 3.0f; break;
	}
	return empirical;
}

__device__ inline uint32_t duplicateToTilesTouched_t(
    const float2 p, const float4 con_o, const dim3 grid,
    const float nu_degree, const float negative_value,
    uint32_t idx, uint32_t off, float depth,
    uint64_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted
    )
{
    return duplicateToTilesTouched(p, con_o, studentCutoff(nu_degree, negative_value, con_o.w), grid, idx, off, depth,
        gaussian_keys_unsorted, gaussian_values_unsorted);
}
