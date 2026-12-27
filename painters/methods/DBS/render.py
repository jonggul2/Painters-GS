import os

import torch

from painters.render import layer_path
from painters.methods.DBS.model import BetaModel, Scene, render as beta_render, render_n_layers


def load(dataset, iteration):
    gaussians = BetaModel(dataset.sh_degree, dataset.sb_number)
    scene = Scene(dataset, gaussians, shuffle=False)
    gaussians.load_ply(os.path.join(layer_path(dataset, iteration, 0), "point_cloud.ply"))
    return gaussians, scene


def render(view, gaussians, layers, pipeline, background, dataset):
    if layers:
        return render_n_layers(view, gaussians, layers, background, dataset)
    return torch.clamp(beta_render(view, gaussians, background, pipe=pipeline)["render"], 0.0, 1.0)
