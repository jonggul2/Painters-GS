#include "submodules/gsplat/cuda/csrc/isect_tiles.cu"

namespace gsplat {
__device__ inline bool accutile_threshold(const float opac, const float beta, float &t) {
    t = 1.0f;
    return (opac > 0.0f) && (beta > 0.0f);
}
}

#include "painters/cuda/gsplat_accutile.h"
