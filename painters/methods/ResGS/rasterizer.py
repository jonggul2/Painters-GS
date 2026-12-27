#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch.nn as nn
import torch
import painters_kernels.ResGS as _upstream
from painters_kernels.ResGS import _C, cpu_deep_copy_tuple
from painters.loader import with_globals


# for an empty input the kernel returns a [0, 0, 3] gradient, which autograd refuses
def _zero_if_empty(grad, ref):
    if ref is not None and ref.numel() == 0 and grad is not None \
            and grad.shape != ref.shape:
        return torch.zeros_like(ref)
    return grad


class _RasterizeGaussians(_upstream._RasterizeGaussians):
    @staticmethod
    def backward(ctx, *grad_outputs):
        grads = list(_upstream._RasterizeGaussians.backward(ctx, *grad_outputs))
        sh = ctx.saved_tensors[6]
        grads[2] = _zero_if_empty(grads[2], sh)
        return tuple(grads)


rasterize_gaussians = with_globals(_upstream.rasterize_gaussians, _RasterizeGaussians=_RasterizeGaussians)


class GaussianRasterizer(_upstream.GaussianRasterizer):
    forward = with_globals(_upstream.GaussianRasterizer.forward, rasterize_gaussians=rasterize_gaussians)


def rasterize_gaussians_fast(
    means3D,
    means2D,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
    eval_mode=False,
):
    return _RasterizeGaussiansFast.apply(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        eval_mode,
    )


class _RasterizeGaussiansFast(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        eval_mode=False,
    ):

        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
            eval_mode,
        )

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                num_rendered, num_buckets, color, radii, geomBuffer, binningBuffer, imgBuffer, sampleBuffer, gs_w = _C.rasterize_gaussians_fast(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw_fast.dump")
                print("\nAn error occured in forward (fast). Please forward snapshot_fw_fast.dump for debugging.")
                raise ex
        else:
            num_rendered, num_buckets, color, radii, geomBuffer, binningBuffer, imgBuffer, sampleBuffer, gs_w = _C.rasterize_gaussians_fast(*args)

        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.num_buckets = num_buckets
        ctx.save_for_backward(colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer, sampleBuffer)
        return color, radii, gs_w

    @staticmethod
    def backward(ctx, grad_out_color, grad_radii, grad_gs_w):

        num_rendered = ctx.num_rendered
        num_buckets = ctx.num_buckets
        raster_settings = ctx.raster_settings
        colors_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer, sampleBuffer = ctx.saved_tensors

        args = (raster_settings.bg,
                means3D,
                radii,
                colors_precomp,
                scales,
                rotations,
                raster_settings.scale_modifier,
                cov3Ds_precomp,
                raster_settings.viewmatrix,
                raster_settings.projmatrix,
                raster_settings.tanfovx,
                raster_settings.tanfovy,
                grad_out_color,
                sh,
                raster_settings.sh_degree,
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                raster_settings.debug,
                num_buckets,
                sampleBuffer)

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations = _C.rasterize_gaussians_fast_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw_fast.dump")
                print("\nAn error occured in backward (fast). Writing snapshot_bw_fast.dump for debugging.\n")
                raise ex
        else:
             grad_means2D, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations = _C.rasterize_gaussians_fast_backward(*args)

        grad_sh = _zero_if_empty(grad_sh, sh)
        grads = (
            grad_means3D,
            grad_means2D,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
            None,
        )

        return grads


class GaussianRasterizerFast(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def forward(self, means3D, means2D, opacities, shs = None, colors_precomp = None, scales = None, rotations = None, cov3D_precomp = None):

        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')

        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')

        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        eval_mode = not torch.is_grad_enabled()
        return rasterize_gaussians_fast(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            raster_settings,
            eval_mode,
        )
