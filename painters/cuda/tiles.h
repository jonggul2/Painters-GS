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
// AccuTile scheme adapted from Speedy-Splat (https://github.com/j-alex-hanson/speedy-splat).

#pragma once

#include <cstdint>

#include "cuda_rasterizer/auxiliary.h"

__device__ inline bool in_frustum_guarded(int idx,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool prefiltered,
	float3& p_view)
{
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	// a NaN or Inf center would index outside the tiles
	if (!isfinite(p_orig.x) || !isfinite(p_orig.y) || !isfinite(p_orig.z))
		return false;

	return in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view);
}

__device__ inline float2 computeEllipseIntersection(
    const float4 con_o, const float disc, const float t, const float2 p,
    const bool isY, const float coord)
{
    float p_u = isY ? p.y : p.x;
    float p_v = isY ? p.x : p.y;
    float coeff = isY ? con_o.x : con_o.z;

    float h = coord - p_u;
    float sqrt_term = sqrt(disc * h * h + t * coeff);

    return {
      (-con_o.y * h - sqrt_term) / coeff + p_v,
      (-con_o.y * h + sqrt_term) / coeff + p_v
    };
}

// calls emit(tile) for every tile that the ellipse d^T con_o d <= t around p touches; returns their number
template <class Emit>
__device__ inline uint32_t forEachTileTouched(
    const float2 p, const float4 con_o, const float t, const dim3 grid, Emit emit)
{
    float disc = con_o.y * con_o.y - con_o.x * con_o.z;

    if (con_o.x <= 0 || con_o.z <= 0 || disc >= 0) {
        return 0;
    }

    if (t <= 0.0f) {
        return 0;
    }

    float x_term = sqrt(-(con_o.y * con_o.y * t) / (disc * con_o.x));
    x_term = (con_o.y < 0) ? x_term : -x_term;
    float y_term = sqrt(-(con_o.y * con_o.y * t) / (disc * con_o.z));
    y_term = (con_o.y < 0) ? y_term : -y_term;

    float2 bbox_argmin = { p.y - y_term, p.x - x_term };
    float2 bbox_argmax = { p.y + y_term, p.x + x_term };

    float2 bbox_min = {
      computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmin.x).x,
      computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmin.y).x
    };
    float2 bbox_max = {
      computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmax.x).y,
      computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmax.y).y
    };

    int2 rect_min = {
        max(0, min((int)grid.x, (int)(bbox_min.x / BLOCK_X))),
        max(0, min((int)grid.y, (int)(bbox_min.y / BLOCK_Y)))
    };
    int2 rect_max = {
        max(0, min((int)grid.x, (int)(bbox_max.x / BLOCK_X + 1))),
        max(0, min((int)grid.y, (int)(bbox_max.y / BLOCK_Y + 1)))
    };

    int y_span = rect_max.y - rect_min.y;
    int x_span = rect_max.x - rect_min.x;

    if (y_span * x_span == 0) {
        return 0;
    }

    bool isY = y_span < x_span;
    float BLOCK_U = isY ? BLOCK_Y : BLOCK_X;
    float BLOCK_V = isY ? BLOCK_X : BLOCK_Y;

    if (isY) {
      rect_min = {rect_min.y, rect_min.x};
      rect_max = {rect_max.y, rect_max.x};

      bbox_min = {bbox_min.y, bbox_min.x};
      bbox_max = {bbox_max.y, bbox_max.x};

      bbox_argmin = {bbox_argmin.y, bbox_argmin.x};
      bbox_argmax = {bbox_argmax.y, bbox_argmax.x};
    }

    uint32_t tiles_count = 0;
    float2 intersect_min_line, intersect_max_line;
    float ellipse_min, ellipse_max;
    float min_line, max_line;

    intersect_max_line = {bbox_max.y, bbox_min.y};

    min_line = rect_min.x * BLOCK_U;
    if (bbox_min.x <= min_line) {
      intersect_min_line = computeEllipseIntersection(
                con_o, disc, t, p, isY, rect_min.x * BLOCK_U);
    } else {
      intersect_min_line = intersect_max_line;
    }

    for (int u = rect_min.x; u < rect_max.x; ++u)
    {
        max_line = min_line + BLOCK_U;
        if (max_line <= bbox_max.x) {
          intersect_max_line = computeEllipseIntersection(
                    con_o, disc, t, p, isY, max_line);
        }

        if (min_line <= bbox_argmin.y && bbox_argmin.y < max_line) {
          ellipse_min = bbox_min.y;
        } else {
          ellipse_min = min(intersect_min_line.x, intersect_max_line.x);
        }

        if (min_line <= bbox_argmax.y && bbox_argmax.y < max_line) {
          ellipse_max = bbox_max.y;
        } else {
          ellipse_max = max(intersect_min_line.y, intersect_max_line.y);
        }

        int min_tile_v = max(rect_min.y,
            min(rect_max.y, (int)(ellipse_min / BLOCK_V))
            );
        int max_tile_v = min(rect_max.y,
            max(rect_min.y, (int)(ellipse_max / BLOCK_V + 1))
            );

        tiles_count += max_tile_v - min_tile_v;
        for (int v = min_tile_v; v < max_tile_v; v++)
        {
          emit(isY ? (u * grid.x + v) : (v * grid.x + u));
        }
        intersect_min_line = intersect_max_line;
        min_line = max_line;
    }
    return tiles_count;
}

// squared distance at which the alpha of a Gaussian falls to 1/255
__device__ inline float alphaCutoff(const float opacity)
{
    return 2.0f * log(opacity * 255.0f);
}

__device__ inline uint32_t duplicateToTilesTouched(
    const float2 p, const float4 con_o, const float t, const dim3 grid,
    uint32_t idx, uint32_t off, float depth,
    uint64_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted
    )
{
    if (gaussian_keys_unsorted == nullptr) {
        return forEachTileTouched(p, con_o, t, grid, [](uint32_t) {});
    }
    return forEachTileTouched(p, con_o, t, grid, [&](uint32_t tile) {
        uint64_t key = tile;
        key <<= 32;
        key |= *((uint32_t*)&depth);
        gaussian_keys_unsorted[off] = key;
        gaussian_values_unsorted[off] = idx;
        off++;
    });
}

__device__ inline uint32_t duplicateToTilesTouched(
    const float2 p, const float4 con_o, const dim3 grid,
    uint32_t idx, uint32_t off, float depth,
    uint64_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted
    )
{
    return duplicateToTilesTouched(p, con_o, alphaCutoff(con_o.w), grid, idx, off, depth,
        gaussian_keys_unsorted, gaussian_values_unsorted);
}
