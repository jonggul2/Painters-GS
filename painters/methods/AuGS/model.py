import torch

from bases.AuGS import gaussian_renderer as _upstream
from bases.AuGS.gaussian_renderer import compute_opacity
from bases.AuGS.scene import Scene as _UpstreamScene
from bases.AuGS.scene.gaussian_model import GaussianModel as _UpstreamGaussianModel
from painters.loader import with_globals
from painters.methods.AuGS.rasterizer import rasterization
from painters.residual.model import render_n_layers as render_n_layers_core


class GaussianModel(_UpstreamGaussianModel):
    def create_from_pcd(self, pcd, cam_infos, spatial_lr_scale):
        self.initial_point_cloud = pcd
        super().create_from_pcd(pcd, cam_infos, spatial_lr_scale)


class Scene(_UpstreamScene):
    def __init__(self, args, gaussians, **kw):
        # loads the CUDA linear algebra library before upstream's four camera threads all do
        try:
            torch.eye(4, device="cuda").inverse()
        except Exception:
            pass
        super().__init__(args, gaussians, **kw)
        if not self.loaded_iter:
            self.initial_point_cloud = gaussians.initial_point_cloud


def _options(pipe):
    fast = bool(pipe.accelerate) if pipe is not None else False
    return dict(near_plane=0.2 if fast else 0.01, accutile=fast,
                per_gauss=fast and torch.is_grad_enabled())


def render(*args, pipe=None, **kw):
    opts = _options(pipe)
    fn = with_globals(_upstream.render, rasterization=lambda **k: rasterization(**k, **opts))
    return fn(*args, **kw)


def _l0_tensors(l0):
    cache = getattr(l0, "_l0_cache", None)
    if cache is None:
        cache = (l0.get_xyz, l0.get_features,
                 l0.get_scaling, l0.get_rotation)
        l0._l0_cache = cache
    return cache


def render_n_layers(viewpoint_camera, l0, layers, bg_color, dataset, base_image=None):
    l0_xyz, l0_feat, l0_sc, l0_rot = _l0_tensors(l0)
    l0_op = l0.get_opacity
    if l0.get_beta.numel() > 0:
        l0_op = compute_opacity(l0_op,
                                l0.get_opacity_dir, l0.get_theta,
                                l0.get_beta,
                                viewpoint_camera.camera_center, l0_xyz)
    return render_n_layers_core(
        viewpoint_camera, l0, layers, bg_color, dataset, base_image,
        (l0_xyz, l0_feat, l0_op, l0_sc, l0_rot), l0.active_sh_degree, "augs")
