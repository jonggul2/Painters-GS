import os

import torch

from painters.render import layer_path
from painters.methods.ResGS.model import GaussianModel, Scene, render as resgs_render, render_n_layers


def load(dataset, iteration):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, shuffle=False, load_train=dataset.render_train)
    scene.cur_resolution = len(scene.resolution_scales) - 1
    if not dataset.render_train:   # the original then has no list per resolution
        scene.train_cameras = [[] for _ in scene.resolution_scales]
    gaussians.load_ply(os.path.join(layer_path(dataset, iteration, 0), "point_cloud.ply"))
    return gaussians, scene


def render(view, gaussians, layers, pipeline, background, dataset):
    if layers:
        return render_n_layers(view, gaussians, layers, background, dataset)
    return torch.clamp(resgs_render(view, gaussians, pipeline, background)["render"], 0.0, 1.0)
