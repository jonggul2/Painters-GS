import numpy as np
import torch
import torch.nn.functional as F
from simple_knn._C import distCUDA2
from tqdm import tqdm

from bases.ScaffoldGS.utils.general_utils import build_rotation
from bases.ScaffoldGS.utils.loss_utils import create_window
from painters.residual.model import GaussianModel, generate_neural_gaussians, prefilter_voxel_combined, render


def build_layer1_shell(dataset, scene):
    layer1 = GaussianModel(
        dataset.feat_dim, dataset.n_offsets, dataset.voxel_size,
        dataset.update_depth, dataset.update_init_factor, dataset.update_hierachy_factor,
        dataset.use_feat_bank, dataset.appearance_dim, dataset.ratio,
        dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist,
        residual=True, sigmoid_scale=dataset.sigmoid_scale)
    layer1.set_appearance(len(scene.getTrainCameras()))
    return layer1


def _ssim_window(device, channel=3, window_size=11):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-coords ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()
    return (g.unsqueeze(1) * g.unsqueeze(0)).expand(channel, 1, -1, -1)


def _error_map(image, gt_image, lambda_dssim, window):
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    blur = lambda x: F.conv2d(x.unsqueeze(0), window, padding=window.size(-1) // 2, groups=window.size(0))
    mu1, mu2 = blur(image), blur(gt_image)
    sigma1_sq = blur(image * image) - mu1 * mu1
    sigma2_sq = blur(gt_image * gt_image) - mu2 * mu2
    sigma12 = blur(image * gt_image) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
    ssim_error = 1 - ssim_map.squeeze(0).mean(dim=0)
    return (1.0 - lambda_dssim) * (image - gt_image).abs().mean(dim=0) + lambda_dssim * ssim_error


# How much of the error of the training views each splat of Layer 0 covers: the gradient of its colour.
def splat_contributions(layer0, background, lambda_dssim):
    l0 = layer0.gaussians
    n_pts = l0.get_xyz.shape[0]
    contributions = torch.zeros(n_pts, device="cuda")

    for view in tqdm(layer0.scene.getTrainCameras(), desc=f"[{layer0.tag} L1-init]"):
        with torch.no_grad():
            image = layer0.render(view, background)
            if layer0.clamp_seed_image:
                image = image.clamp(0, 1)
            gt_image = view.original_image.cuda()
            error_map = _error_map(image, gt_image, lambda_dssim, _ssim_window(image.device))

        fake_color = torch.zeros(n_pts, 3, device="cuda", requires_grad=True)
        rendered = layer0.render(view, background, override_color=fake_color)
        (rendered * error_map.unsqueeze(0)).sum().backward()
        contributions += fake_color.grad.abs().sum(dim=1)

    return (l0.get_xyz.detach(), l0.get_scaling.detach(), l0.get_rotation.detach()), contributions


# The same for ScaffoldGS, whose splats are the offsets of its anchors.
def neural_contributions(l0, scene, pipe, background, lambda_dssim):
    anchors, n_offsets = l0.get_anchor.detach(), l0.n_offsets
    contributions = torch.zeros(anchors.shape[0] * n_offsets, device="cuda")

    for view in tqdm(scene.getTrainCameras(), desc="[ScaffoldGS L1-init]"):
        gt_image = view.original_image.cuda()
        with torch.no_grad():
            visible_mask = prefilter_voxel_combined(view, [l0], pipe, background)[0]
            image = render(view, l0, pipe, background, visible_mask=visible_mask)["render"]
            error_map = _error_map(image, gt_image, lambda_dssim, create_window(11, 3).to(image))

        mask = generate_neural_gaussians(view, l0, visible_mask, is_training=True)[-1]
        num_neural = mask.sum().item()
        if num_neural == 0:
            continue
        fake_color = torch.zeros(num_neural, 3, device="cuda", requires_grad=True)
        rendered = render(view, l0, pipe, background, visible_mask=visible_mask, override_color=fake_color)["render"]
        (rendered * error_map.unsqueeze(0)).sum().backward()

        indices = torch.arange(contributions.shape[0], device="cuda").view(-1, n_offsets)[visible_mask].view(-1)
        contributions[indices[mask]] += fake_color.grad.abs().sum(dim=1)

    parent_scaling = l0.get_scaling.detach()[:, :3]
    identity = torch.zeros((anchors.shape[0], 4), device="cuda")
    identity[:, 0] = 1.0
    xyz = (anchors[:, None, :] + l0._offset.detach() * parent_scaling[:, None, :]).reshape(-1, 3)
    return (xyz, parent_scaling.repeat_interleave(n_offsets, dim=0), identity.repeat_interleave(n_offsets, dim=0)), contributions


# As many splats as upstream would take points of the point cloud (times --l1_init_points_mult), the ones with the
# largest contributions, each with 1 to --l1_init_k points by its rank.
def seed_l1_anchors(layer1, scene, dataset, population, contributions, logger):
    points = scene.initial_point_cloud.points[::layer1.ratio]
    if layer1.voxel_size <= 0:   # as upstream; ScaffoldGS only
        init_dist = distCUDA2(torch.tensor(points).float().cuda()).float().cuda()
        layer1.voxel_size = torch.kthvalue(init_dist, int(init_dist.shape[0] * 0.5))[0].item()
    default_count = len(layer1.voxelize_sample(points, voxel_size=layer1.voxel_size))

    xyz, scaling, rotation = population
    num_selected = max(1, int(default_count * dataset.l1_init_points_mult))
    selected = torch.argsort(contributions, descending=True)[:num_selected]
    centers = xyz[selected]
    ranks = torch.argsort(torch.argsort(contributions[selected])).float() / max(1, num_selected - 1)
    extra = torch.floor((dataset.l1_init_k - 1) * ranks + 0.5).long()
    if int(extra.sum().item()) > 0:
        repeated = selected.repeat_interleave(extra)
        R = build_rotation(rotation[repeated])
        S = scaling[repeated]
        if dataset.l1_init_clamp > 0.0:
            S = S.clamp(max=dataset.l1_init_clamp * layer1.voxel_size)
        noise = torch.randn(len(repeated), 3, device="cuda")
        samples = xyz[repeated] + torch.bmm(R, (S * noise).unsqueeze(-1)).squeeze(-1)
        centers = torch.cat([centers, samples], 0)

    voxelized = layer1.voxelize_sample(centers.cpu().numpy(), voxel_size=layer1.voxel_size)
    positions = torch.tensor(np.asarray(voxelized)).float().cuda()
    layer1.create_from_positions(positions, scene.cameras_extent)
    logger.info(f"[L1-INIT] k={dataset.l1_init_k} mult={dataset.l1_init_points_mult}: {num_selected} of {len(xyz)} "
                f"splats, {len(centers)} points -> {len(positions)} anchors")


def make_layer1(layer0, opt, background):
    layer1 = build_layer1_shell(layer0.dataset, layer0.scene)
    population, contributions = splat_contributions(layer0, background, opt.lambda_dssim)
    seed_l1_anchors(layer1, layer0.scene, layer0.dataset, population, contributions, layer0.logger)
    layer1.training_setup(opt)
    return layer1
