import math

import torch

from bases.DBS.scene import Scene as _UpstreamScene
from bases.DBS.scene.beta_model import BetaModel as _UpstreamBetaModel
from bases.DBS.utils.sh_utils import RGB2SH
from painters.loader import with_globals
from painters.methods.DBS.rasterizer import rasterization
from painters.residual.model import render_n_layers as render_n_layers_core


def _no_print(*args, **kw):
    pass


class BetaModel(_UpstreamBetaModel):
    relocate_gs = with_globals(_UpstreamBetaModel.relocate_gs, print=_no_print)
    add_new_gs = with_globals(_UpstreamBetaModel.add_new_gs, print=_no_print)

    def create_from_pcd(self, pcd, spatial_lr_scale):
        self.initial_point_cloud = pcd
        super().create_from_pcd(pcd, spatial_lr_scale)

    def render(self, viewpoint_camera, render_mode="RGB", mask=None, pipe=None):
        opts = _options(pipe)
        fn = with_globals(_UpstreamBetaModel.render,
                          rasterization=lambda **kw: rasterization(**kw, **opts))
        return fn(self, viewpoint_camera, render_mode, mask)


class Scene(_UpstreamScene):
    def __init__(self, args, beta_model, **kw):
        super().__init__(args, beta_model, **kw)
        if not self.loaded_iter:
            self.initial_point_cloud = beta_model.initial_point_cloud


def _options(pipe):
    fast = bool(pipe.accelerate) if pipe is not None else False
    return dict(near_plane=0.2 if fast else 0.01, accutile=fast,
                per_gauss=fast and torch.is_grad_enabled())


def render(viewpoint_camera, pc: BetaModel, bg_color: torch.Tensor,
           override_color=None, pipe=None):
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    focal_length_x = viewpoint_camera.image_width / (2.0 * tanfovx)
    focal_length_y = viewpoint_camera.image_height / (2.0 * tanfovy)
    K = torch.tensor(
        [
            [focal_length_x, 0, viewpoint_camera.image_width / 2.0],
            [0, focal_length_y, viewpoint_camera.image_height / 2.0],
            [0, 0, 1],
        ],
        device="cuda",
    )

    means3D = pc.get_xyz
    opacity = pc.get_opacity
    betas = pc.get_beta

    scales = pc.get_scaling
    rotations = pc.get_rotation
    if override_color is not None:
        colors = override_color
        sh_degree = None
        sb_number = None
        sb_params = None
    else:
        colors = pc.get_shs
        sh_degree = pc.active_sh_degree
        sb_number = pc.sb_number
        sb_params = pc.get_sb_params

    viewmat = viewpoint_camera.world_view_transform.transpose(0, 1)
    render_colors, _, _ = rasterization(
        means=means3D,
        quats=rotations,
        scales=scales,
        opacities=opacity.squeeze(-1),
        betas=betas.squeeze(-1),
        colors=colors,
        viewmats=viewmat[None],
        Ks=K[None],
        backgrounds=bg_color[None],
        width=int(viewpoint_camera.image_width),
        height=int(viewpoint_camera.image_height),
        packed=False,
        sh_degree=sh_degree,
        sb_number=sb_number,
        sb_params=sb_params,
        render_mode="RGB",
        **_options(pipe),
    )
    return {"render": render_colors[0, :, :, :3].permute(2, 0, 1)}


def _l0_tensors(l0):
    cache = getattr(l0, "_l0_cache", None)
    if cache is None:
        cache = (l0.get_xyz, l0.get_shs,
                 l0.get_scaling, l0.get_rotation,
                 l0.get_opacity, l0.get_beta, l0.get_sb_params)
        l0._l0_cache = cache
    return cache


def render_n_layers(viewpoint_camera, l0, layers, bg_color, dataset, base_image=None):
    from painters_kernels.DBS.cuda._wrapper import spherical_harmonics, spherical_beta

    xyz, shs, scaling, rotation, opacity, betas, sb_params = _l0_tensors(l0)
    dirs = xyz[None, :, :] - viewpoint_camera.camera_center[None, None, :]
    colors = spherical_harmonics(int(l0.active_sh_degree), dirs,
                                 shs.expand(1, -1, -1, -1))
    colors = torch.clamp_min(colors + 0.5, 0.0)
    if l0.sb_number:
        colors = spherical_beta(l0.sb_number, dirs, colors, sb_params.expand(1, -1, -1, -1))
        colors = torch.clamp_min(colors, 0.0)
    return render_n_layers_core(
        viewpoint_camera, l0, layers, bg_color, dataset, base_image,
        (xyz, RGB2SH(colors[0]).unsqueeze(1).contiguous(), opacity, scaling, rotation, betas),
        l0_kind="beta")
