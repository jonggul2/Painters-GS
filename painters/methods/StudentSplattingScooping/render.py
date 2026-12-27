import os

import torch

from painters.render import layer_path
from painters.methods.StudentSplattingScooping.model import NTModel, Scene_nt, render as sss_render, \
    render_n_layers


def load(dataset, iteration):
    gaussians = NTModel(dataset.sh_degree, dataset.nu_degree)
    scene = Scene_nt(dataset, gaussians, shuffle=False)
    gaussians.load_ply(os.path.join(layer_path(dataset, iteration, 0), "point_cloud.ply"))
    return gaussians, scene


def render(view, gaussians, layers, pipeline, background, dataset):
    if layers:
        return render_n_layers(view, gaussians, layers, background, dataset)
    return torch.clamp(sss_render(view, gaussians, pipeline, background)["render"], 0.0, 1.0)
