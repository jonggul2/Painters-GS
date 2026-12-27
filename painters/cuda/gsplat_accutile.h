// Derived from gsplat (Apache-2.0, painters/methods/DBS/cuda/LICENSE).
// AccuTile scheme adapted from Speedy-Splat (https://github.com/j-alex-hanson/speedy-splat).
// The including file defines accutile_threshold(): the ellipse d^T conic d = t that bounds a splat.
#pragma once
#include <tuple>

namespace gsplat {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
isect_tiles_accutile_tensor(
    const torch::Tensor &means2d,
    const torch::Tensor &radii,
    const torch::Tensor &depths,
    const at::optional<torch::Tensor> &camera_ids,
    const at::optional<torch::Tensor> &primitive_ids,
    const torch::Tensor &conics,
    const torch::Tensor &opacities,
    const at::optional<torch::Tensor> &betas,
    const uint32_t C,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const bool sort,
    const bool double_buffer
);

}

#ifdef __CUDACC__
namespace gsplat {

__device__ inline float2 accutile_ellipse_intersection(
    const float3 con, const float disc, const float t, const float2 p,
    const bool isY, const float coord
) {
    float p_u = isY ? p.y : p.x;
    float p_v = isY ? p.x : p.y;
    float coeff = isY ? con.x : con.z;

    float h = coord - p_u;
    float sqrt_term = sqrt(disc * h * h + t * coeff);

    return {
        (-con.y * h - sqrt_term) / coeff + p_v,
        (-con.y * h + sqrt_term) / coeff + p_v
    };
}

__device__ inline uint32_t accutile_process_tiles(
    const float3 con, const float disc, const float t, const float2 p,
    float2 bbox_min, float2 bbox_max,
    float2 bbox_argmin, float2 bbox_argmax,
    int2 rect_min, int2 rect_max,
    const uint32_t tile_size, const uint32_t tile_width, const bool isY,
    const int64_t cid_enc, const int64_t depth_id_enc, const uint32_t idx,
    int64_t cur_idx,
    int64_t *__restrict__ isect_ids, int32_t *__restrict__ flatten_ids
) {
    float BLOCK_U = (float)tile_size;
    float BLOCK_V = (float)tile_size;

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
        intersect_min_line = accutile_ellipse_intersection(
            con, disc, t, p, isY, rect_min.x * BLOCK_U);
    } else {
        intersect_min_line = intersect_max_line;
    }

    for (int u = rect_min.x; u < rect_max.x; ++u) {
        max_line = min_line + BLOCK_U;
        if (max_line <= bbox_max.x) {
            intersect_max_line = accutile_ellipse_intersection(
                con, disc, t, p, isY, max_line);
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
            min(rect_max.y, (int)(ellipse_min / BLOCK_V)));
        int max_tile_v = min(rect_max.y,
            max(rect_min.y, (int)(ellipse_max / BLOCK_V + 1)));

        tiles_count += max_tile_v - min_tile_v;
        if (isect_ids != nullptr) {
            for (int v = min_tile_v; v < max_tile_v; v++) {
                int64_t tile_id = isY ? ((int64_t)u * tile_width + v)
                                      : ((int64_t)v * tile_width + u);
                isect_ids[cur_idx] = cid_enc | (tile_id << 32) | depth_id_enc;
                flatten_ids[cur_idx] = static_cast<int32_t>(idx);
                ++cur_idx;
            }
        }
        intersect_min_line = intersect_max_line;
        min_line = max_line;
    }
    return tiles_count;
}

__device__ inline uint32_t accutile_tiles_touched(
    const float2 p, const float3 con, const float opac, const float beta,
    const uint32_t tile_size, const uint32_t tile_width,
    const uint32_t tile_height,
    const int64_t cid_enc, const int64_t depth_id_enc, const uint32_t idx,
    const int64_t cur_idx,
    int64_t *__restrict__ isect_ids, int32_t *__restrict__ flatten_ids
) {
    float disc = con.y * con.y - con.x * con.z;
    if (con.x <= 0 || con.z <= 0 || disc >= 0) {
        return 0;
    }

    float t;
    if (!accutile_threshold(opac, beta, t)) {
        return 0;
    }

    float x_term = sqrt(-(con.y * con.y * t) / (disc * con.x));
    x_term = (con.y < 0) ? x_term : -x_term;
    float y_term = sqrt(-(con.y * con.y * t) / (disc * con.z));
    y_term = (con.y < 0) ? y_term : -y_term;

    float2 bbox_argmin = { p.y - y_term, p.x - x_term };
    float2 bbox_argmax = { p.y + y_term, p.x + x_term };

    float2 bbox_min = {
        accutile_ellipse_intersection(con, disc, t, p, true, bbox_argmin.x).x,
        accutile_ellipse_intersection(con, disc, t, p, false, bbox_argmin.y).x
    };
    float2 bbox_max = {
        accutile_ellipse_intersection(con, disc, t, p, true, bbox_argmax.x).y,
        accutile_ellipse_intersection(con, disc, t, p, false, bbox_argmax.y).y
    };

    int2 rect_min = {
        max(0, min((int)tile_width, (int)(bbox_min.x / tile_size))),
        max(0, min((int)tile_height, (int)(bbox_min.y / tile_size)))
    };
    int2 rect_max = {
        max(0, min((int)tile_width, (int)(bbox_max.x / tile_size + 1))),
        max(0, min((int)tile_height, (int)(bbox_max.y / tile_size + 1)))
    };

    int y_span = rect_max.y - rect_min.y;
    int x_span = rect_max.x - rect_min.x;

    if (y_span * x_span == 0) {
        return 0;
    }

    bool isY = y_span < x_span;
    return accutile_process_tiles(
        con, disc, t, p,
        bbox_min, bbox_max,
        bbox_argmin, bbox_argmax,
        rect_min, rect_max,
        tile_size, tile_width, isY,
        cid_enc, depth_id_enc, idx, cur_idx,
        isect_ids, flatten_ids);
}

template <typename T>
__global__ void isect_tiles_accutile(
    const bool packed,
    const uint32_t C,
    const uint32_t N,
    const uint32_t nnz,
    const int64_t *__restrict__ camera_ids,
    const int64_t *__restrict__ primitive_ids,
    const T *__restrict__ means2d,
    const int32_t *__restrict__ radii,
    const T *__restrict__ depths,
    const T *__restrict__ conics,
    const T *__restrict__ opacities,
    const T *__restrict__ betas,
    const int64_t *__restrict__ cum_tiles_per_gauss,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const uint32_t tile_n_bits,
    int32_t *__restrict__ tiles_per_gauss,
    int64_t *__restrict__ isect_ids,
    int32_t *__restrict__ flatten_ids
) {
    using OpT = typename OpType<T>::type;

    uint32_t idx = cg::this_grid().thread_rank();
    bool first_pass = cum_tiles_per_gauss == nullptr;
    if (idx >= (packed ? nnz : C * N)) {
        return;
    }

    const OpT radius = radii[idx];
    if (radius <= 0) {
        if (first_pass) {
            tiles_per_gauss[idx] = 0;
        }
        return;
    }

    vec2<OpT> mean2d = glm::make_vec2(means2d + 2 * idx);

    float2 p = {(float)mean2d.x, (float)mean2d.y};
    float3 con = {(float)conics[3 * idx],
                  (float)conics[3 * idx + 1],
                  (float)conics[3 * idx + 2]};
    float opac = (float)opacities[idx];
    float beta = betas ? (float)betas[idx] : 0.0f;
    if (first_pass) {
        tiles_per_gauss[idx] = static_cast<int32_t>(accutile_tiles_touched(
            p, con, opac, beta, tile_size, tile_width, tile_height,
            0, 0, idx, 0, nullptr, nullptr));
        return;
    }
    int64_t acc_cid;
    if (packed) {
        acc_cid = camera_ids[idx];
    } else {
        acc_cid = idx / N;
    }
    const int64_t acc_cid_enc = acc_cid << (32 + tile_n_bits);
    int64_t acc_depth_enc = (int64_t) * (int32_t *)&(depths[idx]);
    int64_t acc_cur = (idx == 0) ? 0 : cum_tiles_per_gauss[idx - 1];
    accutile_tiles_touched(
        p, con, opac, beta, tile_size, tile_width, tile_height,
        acc_cid_enc, acc_depth_enc, idx, acc_cur,
        isect_ids, flatten_ids);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
isect_tiles_accutile_tensor(
    const torch::Tensor &means2d,
    const torch::Tensor &radii,
    const torch::Tensor &depths,
    const at::optional<torch::Tensor> &camera_ids,
    const at::optional<torch::Tensor> &primitive_ids,
    const torch::Tensor &conics,
    const torch::Tensor &opacities,
    const at::optional<torch::Tensor> &betas,
    const uint32_t C,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const bool sort,
    const bool double_buffer
) {
    GSPLAT_DEVICE_GUARD(means2d);
    GSPLAT_CHECK_INPUT(means2d);
    GSPLAT_CHECK_INPUT(radii);
    GSPLAT_CHECK_INPUT(depths);
    if (camera_ids.has_value()) {
        GSPLAT_CHECK_INPUT(camera_ids.value());
    }
    if (primitive_ids.has_value()) {
        GSPLAT_CHECK_INPUT(primitive_ids.value());
    }
    GSPLAT_CHECK_INPUT(conics);
    GSPLAT_CHECK_INPUT(opacities);
    if (betas.has_value()) {
        GSPLAT_CHECK_INPUT(betas.value());
    }
    bool packed = means2d.dim() == 2;

    uint32_t N = 0, nnz = 0, total_elems = 0;
    int64_t *camera_ids_ptr = nullptr;
    int64_t *primitive_ids_ptr = nullptr;
    if (packed) {
        nnz = means2d.size(0);
        total_elems = nnz;
        TORCH_CHECK(
            camera_ids.has_value() && primitive_ids.has_value(),
            "When packed is set, camera_ids and primitive_ids must be provided."
        );
        camera_ids_ptr = camera_ids.value().data_ptr<int64_t>();
        primitive_ids_ptr = primitive_ids.value().data_ptr<int64_t>();
    } else {
        N = means2d.size(1);
        total_elems = C * N;
    }

    uint32_t n_tiles = tile_width * tile_height;
    at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();

    uint32_t tile_n_bits = (uint32_t)floor(log2(n_tiles)) + 1;
    uint32_t cam_n_bits = (uint32_t)floor(log2(C)) + 1;
    assert(tile_n_bits + cam_n_bits <= 32);

    torch::Tensor tiles_per_gauss =
        torch::empty_like(depths, depths.options().dtype(torch::kInt));

    int64_t n_isects;
    torch::Tensor cum_tiles_per_gauss;
    if (total_elems) {
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::Half,
            at::ScalarType::BFloat16,
            means2d.scalar_type(),
            "isect_tiles_total_elems",
            [&]() {
                isect_tiles_accutile<<<
                    (total_elems + GSPLAT_N_THREADS - 1) / GSPLAT_N_THREADS,
                    GSPLAT_N_THREADS,
                    0,
                    stream>>>(
                    packed,
                    C,
                    N,
                    nnz,
                    camera_ids_ptr,
                    primitive_ids_ptr,
                    reinterpret_cast<scalar_t *>(means2d.data_ptr<scalar_t>()),
                    radii.data_ptr<int32_t>(),
                    depths.data_ptr<scalar_t>(),
                    conics.data_ptr<scalar_t>(),
                    opacities.data_ptr<scalar_t>(),
                    betas.has_value() ? betas.value().data_ptr<scalar_t>() : nullptr,
                    nullptr,
                    tile_size,
                    tile_width,
                    tile_height,
                    tile_n_bits,
                    tiles_per_gauss.data_ptr<int32_t>(),
                    nullptr,
                    nullptr
                );
            }
        );
        cum_tiles_per_gauss = torch::cumsum(tiles_per_gauss.view({-1}), 0);
        n_isects = cum_tiles_per_gauss[-1].item<int64_t>();
    } else {
        n_isects = 0;
    }

    torch::Tensor isect_ids =
        torch::empty({n_isects}, depths.options().dtype(torch::kLong));
    torch::Tensor flatten_ids =
        torch::empty({n_isects}, depths.options().dtype(torch::kInt));
    if (n_isects) {
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::Half,
            at::ScalarType::BFloat16,
            means2d.scalar_type(),
            "isect_tiles_n_isects",
            [&]() {
                isect_tiles_accutile<<<
                    (total_elems + GSPLAT_N_THREADS - 1) / GSPLAT_N_THREADS,
                    GSPLAT_N_THREADS,
                    0,
                    stream>>>(
                    packed,
                    C,
                    N,
                    nnz,
                    camera_ids_ptr,
                    primitive_ids_ptr,
                    reinterpret_cast<scalar_t *>(means2d.data_ptr<scalar_t>()),
                    radii.data_ptr<int32_t>(),
                    depths.data_ptr<scalar_t>(),
                    conics.data_ptr<scalar_t>(),
                    opacities.data_ptr<scalar_t>(),
                    betas.has_value() ? betas.value().data_ptr<scalar_t>() : nullptr,
                    cum_tiles_per_gauss.data_ptr<int64_t>(),
                    tile_size,
                    tile_width,
                    tile_height,
                    tile_n_bits,
                    nullptr,
                    isect_ids.data_ptr<int64_t>(),
                    flatten_ids.data_ptr<int32_t>()
                );
            }
        );
    }

    if (n_isects && sort) {
        torch::Tensor isect_ids_sorted = torch::empty_like(isect_ids);
        torch::Tensor flatten_ids_sorted = torch::empty_like(flatten_ids);

        if (double_buffer) {
            cub::DoubleBuffer<int64_t> d_keys(
                isect_ids.data_ptr<int64_t>(),
                isect_ids_sorted.data_ptr<int64_t>()
            );
            cub::DoubleBuffer<int32_t> d_values(
                flatten_ids.data_ptr<int32_t>(),
                flatten_ids_sorted.data_ptr<int32_t>()
            );
            GSPLAT_CUB_WRAPPER(
                cub::DeviceRadixSort::SortPairs,
                d_keys,
                d_values,
                n_isects,
                0,
                32 + tile_n_bits + cam_n_bits,
                stream
            );
            switch (d_keys.selector) {
            case 0:
                isect_ids_sorted = isect_ids;
                break;
            case 1:
                break;
            }
            switch (d_values.selector) {
            case 0:
                flatten_ids_sorted = flatten_ids;
                break;
            case 1:
                break;
            }
        } else {
            GSPLAT_CUB_WRAPPER(
                cub::DeviceRadixSort::SortPairs,
                isect_ids.data_ptr<int64_t>(),
                isect_ids_sorted.data_ptr<int64_t>(),
                flatten_ids.data_ptr<int32_t>(),
                flatten_ids_sorted.data_ptr<int32_t>(),
                n_isects,
                0,
                32 + tile_n_bits + cam_n_bits,
                stream
            );
        }
        return std::make_tuple(
            tiles_per_gauss, isect_ids_sorted, flatten_ids_sorted
        );
    } else {
        return std::make_tuple(tiles_per_gauss, isect_ids, flatten_ids);
    }
}

}
#endif
