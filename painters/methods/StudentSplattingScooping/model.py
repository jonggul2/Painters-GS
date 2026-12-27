import os

from bases.StudentSplattingScooping import t_renderer as _upstream
from bases.StudentSplattingScooping.scene import Scene_nt as _UpstreamScene
from bases.StudentSplattingScooping.scene.nt_model import NTModel as _UpstreamNTModel
from painters.loader import with_globals
from painters.methods.StudentSplattingScooping.rasterizer import TRasterizerFast
from painters.residual.model import render_n_layers as render_n_layers_core


class NTModel(_UpstreamNTModel):
    def create_from_pcd(self, pcd, *args, **kw):
        self.initial_point_cloud = pcd
        super().create_from_pcd(pcd, *args, **kw)


class Scene_nt(_UpstreamScene):
    def __init__(self, args, primitives, **kw):
        super().__init__(args, primitives, **kw)
        if not self.loaded_iter:
            self.initial_point_cloud = primitives.initial_point_cloud

    def save(self, iteration, layer=0):
        layer_dir = os.path.join(self.model_path, "point_cloud",
                                 f"iteration_{iteration}", f"layer_{layer}")
        os.makedirs(layer_dir, exist_ok=True)
        self.primitives.save_ply(os.path.join(layer_dir, "point_cloud.ply"))


_render_fast = with_globals(_upstream.render, TRasterizer=TRasterizerFast)


def render(viewpoint_camera, pc, pipe, *args, **kw):
    fn = _render_fast if pipe.accelerate else _upstream.render
    return fn(viewpoint_camera, pc, pipe, *args, **kw)


def _l0_tensors(l0):
    cache = getattr(l0, "_l0_cache", None)
    if cache is None:
        cache = (l0.get_xyz, l0.get_features, l0.get_opacity,
                 l0.get_scaling, l0.get_rotation,
                 l0.get_nu_degree, l0.get_negative)
        l0._l0_cache = cache
    return cache


def render_n_layers(viewpoint_camera, l0, layers, bg_color, dataset, base_image=None):
    return render_n_layers_core(
        viewpoint_camera, l0, layers, bg_color, dataset, base_image,
        _l0_tensors(l0), l0.active_sh_degree, "student_t")
