import torch

from painters.residual.model import GaussianModel, Scene, prefilter_voxel, render as render_l0, render_n_layers


def load(dataset, iteration):
    gaussians = GaussianModel(dataset.feat_dim, dataset.n_offsets, dataset.voxel_size, dataset.update_depth, dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank,
                              dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    gaussians.eval()
    return gaussians, scene


def render(view, gaussians, layers, pipeline, background, dataset):
    if layers:
        return render_n_layers(view, None, [gaussians, *layers], background, dataset)
    voxel_visible_mask = prefilter_voxel(view, gaussians, pipeline, background)
    return torch.clamp(render_l0(view, gaussians, pipeline, background, visible_mask=voxel_visible_mask)["render"], 0.0, 1.0)
