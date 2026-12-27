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
from painters_kernels.IBGS import _C, cpu_deep_copy_tuple


def rasterize_gaussians_fast(
    means3D,
    means2D,
    means2D_abs,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    all_map,
    raster_settings,
    eval_mode=False,
):
    return _RasterizeGaussiansFast.apply(
        means3D,
        means2D,
        means2D_abs,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        all_map,
        raster_settings,
        eval_mode,
    )

class _RasterizeGaussiansFast(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        means2D_abs,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        all_maps,
        raster_settings,
        eval_mode=False,
    ):
        eval_mode = bool(eval_mode) or raster_settings.render_depth_only

        args = (
            raster_settings.bg,
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            all_maps,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.ref_to_src_list,
            raster_settings.src_cam_pos,
            raster_settings.src_images,
            raster_settings.src_rendered_depths,
            raster_settings.nb_src_images,
            raster_settings.buffer_length,
            raster_settings.depth_error_threshold,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.render_geo,
            raster_settings.render_depth_only,
            raster_settings.debug,
            eval_mode,
        )

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                (num_rendered, num_buckets, color, radii,
                    out_normal_map,
                    out_median_intersected_depth,
                    out_cam_feat, out_warped_image,
                    out_min_depth_diff,
                    out_camera_ray, out_use_first_src_frame,
                    geomBuffer, binningBuffer, imgBuffer, sampleBuffer) = _C.rasterize_gaussians_fast(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw_fast.dump")
                print("\nAn error occured in forward (fast). Please forward snapshot_fw_fast.dump for debugging.")
                raise ex
        else:
            (num_rendered, num_buckets, color, radii,
                out_normal_map,
                out_median_intersected_depth,
                out_cam_feat, out_warped_image,
                out_min_depth_diff,
                out_camera_ray, out_use_first_src_frame,
                geomBuffer, binningBuffer, imgBuffer, sampleBuffer) = _C.rasterize_gaussians_fast(*args)

        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.num_buckets = num_buckets
        ctx.save_for_backward(out_normal_map,
                            out_median_intersected_depth,
                            out_warped_image,
                            colors_precomp, all_maps, means3D, scales, rotations, cov3Ds_precomp, radii, sh,
                            geomBuffer, binningBuffer, imgBuffer, sampleBuffer)
        return (color, radii,
                out_normal_map,
                out_median_intersected_depth,
                out_cam_feat, out_warped_image,
                out_min_depth_diff,
                out_camera_ray, out_use_first_src_frame
                )

    @staticmethod
    def backward(ctx, grad_out_color, grad_radii,
                 grad_out_normal_map,
                grad_out_median_intersected_depth,
                grad_out_cam_feat, grad_out_warped_image,
                grad_out_min_depth_diff,
                grad_out_camera_ray, grad_out_use_first_src_frame
                ):

        num_rendered = ctx.num_rendered
        num_buckets = ctx.num_buckets
        raster_settings = ctx.raster_settings
        (normal_map_pixels,
            median_intersected_depth_pixels,
            warped_image_pixels,
            colors_precomp, all_maps, means3D, scales, rotations, cov3Ds_precomp, radii, sh,
            geomBuffer, binningBuffer, imgBuffer, sampleBuffer) = ctx.saved_tensors

        args = (raster_settings.bg,
                normal_map_pixels,
                median_intersected_depth_pixels,
                warped_image_pixels,
                means3D,
                radii,
                colors_precomp,
                all_maps,
                scales,
                rotations,
                raster_settings.scale_modifier,
                cov3Ds_precomp,
                raster_settings.viewmatrix,
                raster_settings.projmatrix,
                raster_settings.ref_to_src_list,
                raster_settings.src_cam_pos,
                raster_settings.src_images,
                raster_settings.src_rendered_depths,
                raster_settings.nb_src_images,
                raster_settings.tanfovx,
                raster_settings.tanfovy,
                grad_out_color,
                grad_out_normal_map,
                grad_out_median_intersected_depth,
                grad_out_warped_image,
                sh,
                raster_settings.sh_degree,
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                raster_settings.render_geo,
                raster_settings.debug,
                num_buckets,
                sampleBuffer)

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                grad_means2D, grad_means2D_abs, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_all_map = _C.rasterize_gaussians_fast_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw_fast.dump")
                print("\nAn error occured in backward (fast). Writing snapshot_bw_fast.dump for debugging.\n")
                raise ex
        else:
             grad_means2D, grad_means2D_abs, grad_colors_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_all_map = _C.rasterize_gaussians_fast_backward(*args)

        grads = (
            grad_means3D,
            grad_means2D,
            grad_means2D_abs,
            grad_sh,
            grad_colors_precomp,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            grad_all_map,
            None,
            None,
        )

        return grads

class GaussianRasterizerFast(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def forward(self, means3D, means2D, means2D_abs, opacities, shs = None, colors_precomp = None, scales = None, rotations = None, cov3D_precomp = None, all_map=None):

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
        if all_map is None:
            all_map = torch.Tensor([])

        eval_mode = not torch.is_grad_enabled()
        return rasterize_gaussians_fast(
            means3D,
            means2D,
            means2D_abs,
            shs,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            all_map,
            raster_settings,
            eval_mode,
        )
