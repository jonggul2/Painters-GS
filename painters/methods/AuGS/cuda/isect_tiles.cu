#include "submodules/gsplat/gsplat/cuda/csrc/isect_tiles.cu"

namespace gsplat {
__device__ inline bool accutile_threshold(const float opac, const float beta, float &t) {
    t = 2.0f * log(opac * 255.0f);
    return !(t <= 0.0f);
}
}

#include "painters/cuda/gsplat_accutile.h"
