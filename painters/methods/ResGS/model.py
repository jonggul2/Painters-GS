import os

from bases.ResGS import gaussian_renderer as _upstream
from bases.ResGS.scene import Scene as _UpstreamScene
from bases.ResGS.scene.gaussian_model import GaussianModel as _UpstreamGaussianModel
from painters.loader import with_globals
from painters.methods.ResGS.rasterizer import GaussianRasterizer, GaussianRasterizerFast
from painters.residual.model import render_n_layers as render_n_layers_core


class GaussianModel(_UpstreamGaussianModel):
    def create_from_pcd(self, pcd, spatial_lr_scale):
        self.initial_point_cloud = pcd
        super().create_from_pcd(pcd, spatial_lr_scale)

    def reduce_opacity(self, factor=0.8):
        opacity_new = self.get_opacity * factor
        opacity_new = self.inverse_opacity_activation(opacity_new)
        optimizable_tensors = self.replace_tensor_to_optimizer(opacity_new, "pts_opacity")
        self._opacity = optimizable_tensors["pts_opacity"]


class Scene(_UpstreamScene):
    def __init__(self, args, gaussians, **kw):
        super().__init__(args, gaussians, **kw)
        if not self.loaded_iter:
            self.initial_point_cloud = gaussians.initial_point_cloud

    def save(self, iteration, layer=0):
        layer_dir = os.path.join(self.model_path, "point_cloud",
                                 f"iteration_{iteration}", f"layer_{layer}")
        os.makedirs(layer_dir, exist_ok=True)
        self.gaussians.save(layer_dir, only_ply=True)


_render_stock = with_globals(_upstream.render, GaussianRasterizer=GaussianRasterizer)
_render_fast = with_globals(_upstream.render, GaussianRasterizer=GaussianRasterizerFast)


def render(viewpoint_camera, pc, pipe, *args, **kw):
    fn = _render_fast if pipe.accelerate else _render_stock
    return fn(viewpoint_camera, pc, pipe, *args, **kw)


def _l0_tensors(l0):
    cache = getattr(l0, "_l0_cache", None)
    if cache is None:
        cache = (l0.get_xyz, l0.get_features, l0.get_opacity,
                 l0.get_scaling, l0.get_rotation)
        l0._l0_cache = cache
    return cache


def render_n_layers(viewpoint_camera, l0, layers, bg_color, dataset, base_image=None):
    return render_n_layers_core(
        viewpoint_camera, l0, layers, bg_color, dataset, base_image,
        _l0_tensors(l0), l0.active_sh_degree)
