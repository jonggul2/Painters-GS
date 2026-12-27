import os

import numpy as np
import torch
from PIL import Image

from bases.IBGS import gaussian_renderer as _upstream
from bases.IBGS.scene import Scene as _UpstreamScene
from bases.IBGS.scene import dataset_readers as _readers
from bases.IBGS.utils import camera_utils as _camera_utils
from painters.loader import with_globals
from painters.methods.IBGS.rasterizer import GaussianRasterizerFast


# upstream rewrites points3D.ply in the dataset at every start; here only a missing one is written
def _read_colmap_scene_info(*args, **kw):
    points = []

    def read_text(path):
        try:
            return _readers.read_points3D_text(path)
        except Exception:
            return None, None, None

    def store(path, xyz, rgb):
        points[:] = xyz, rgb
        if xyz is not None and not os.path.exists(path):
            _readers.storePly(path, xyz, rgb)

    def fetch(path):
        xyz, rgb = points
        return _readers.BasicPointCloud(
            points=xyz.astype(np.float32),
            colors=rgb.astype(np.uint8) / 255.0,
            normals=np.zeros_like(xyz, dtype=np.float32))

    return with_globals(_readers.readColmapSceneInfo, read_points3D_text=read_text,
                        storePly=store, fetchPly=fetch)(*args, **kw)


def _load_cam(args, id, cam_info, resolution_scale):
    with Image.open(cam_info.image_path) as image:
        width, height = image.size
    return _camera_utils.loadCam(args, id, cam_info._replace(width=width, height=height),
                                 resolution_scale)


_camera_list = with_globals(_camera_utils.cameraList_from_camInfos, loadCam=_load_cam)


class Scene(_UpstreamScene):
    def __init__(self, *args, **kw):
        def keep_points(read):
            def scene_info(*a):
                info = read(*a)
                self.initial_point_cloud = info.point_cloud
                return info
            return scene_info

        readers = {**_readers.sceneLoadTypeCallbacks, "Colmap": _read_colmap_scene_info}
        with_globals(_UpstreamScene.__init__, cameraList_from_camInfos=_camera_list,
                     sceneLoadTypeCallbacks={k: keep_points(f) for k, f in readers.items()}
                     )(self, *args, **kw)


def _with_fast_kernel(**names):
    names["PlaneGaussianRasterizer"] = GaussianRasterizerFast
    return with_globals(_upstream.render, **names,
                        render_depth=with_globals(_upstream.render_depth, **names))


_render_fast = _with_fast_kernel()


# torch inside upstream's render: `zeros_like(xyz) + 0`, made twice per call, gives one shared tensor
class _SharedZeros:
    def __init__(self, zeros):
        self._held = zeros

    def zeros_like(self, *args, **kw):
        return self

    def __add__(self, other):
        return self._held

    def __getattr__(self, name):
        return getattr(torch, name)


class _L0Tensors:
    def __init__(self, pc):
        self._pc = pc
        self.get_xyz = pc.get_xyz
        self.get_features = pc.get_features
        self.get_opacity = pc.get_opacity
        self.get_scaling = pc.get_scaling
        self.get_rotation = pc.get_rotation
        self.render = _with_fast_kernel(torch=_SharedZeros(torch.zeros_like(pc.get_xyz)))

    def __getattr__(self, name):
        return getattr(self._pc, name)


def render(viewpoint_camera, pc, scene, pipe, *args, **kw):
    if not pipe.accelerate:
        return _upstream.render(viewpoint_camera, pc, scene, pipe, *args, **kw)
    if torch.is_grad_enabled() or not getattr(pipe, "ours_render", False):
        return _render_fast(viewpoint_camera, pc, scene, pipe, *args, **kw)
    if getattr(pc, "_l0_cache", None) is None:
        pc._l0_cache = _L0Tensors(pc)
    static = pc._l0_cache
    return static.render(viewpoint_camera, static, scene, pipe, *args, **kw)
