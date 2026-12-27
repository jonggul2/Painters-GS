import functools
import math
import os
import types

import torch
from simple_knn._C import distCUDA2
from torch import nn

from bases.ScaffoldGS import gaussian_renderer as _upstream
from bases.ScaffoldGS.scene import Scene as _UpstreamScene
from bases.ScaffoldGS.scene.gaussian_model import GaussianModel as _UpstreamGaussianModel
from bases.ScaffoldGS.utils.general_utils import inverse_sigmoid
from bases.ScaffoldGS.utils.system_utils import mkdir_p
from painters.args import LAYER_KERNEL_BYTES, layer_kernel_bytes
from painters.loader import with_globals
from painters.residual.rasterizer import (
    _C, GaussianRasterizationSettings, GaussianRasterizer, GaussianRasterizerFast)


class _ShiftedSigmoid(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return torch.sigmoid(x) * self.scale - self.scale / 2


class GaussianModel(_UpstreamGaussianModel):
    # torch 2.6 changed the default of torch.load
    load_mlp_checkpoints = with_globals(_UpstreamGaussianModel.load_mlp_checkpoints, torch=types.SimpleNamespace(
        load=functools.partial(torch.load, weights_only=False), jit=torch.jit))

    def __init__(self, *args, residual: bool = False, sigmoid_scale: float = 1.0, **kw):
        super().__init__(*args, **kw)
        self.residual = residual
        self.sigmoid_scale = sigmoid_scale
        if self.residual:
            self.mlp_color[-1] = _ShiftedSigmoid(self.sigmoid_scale)

    @property
    # upstream's without its multiplication by 1.0
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    def create_from_positions(self, positions, spatial_lr_scale):
        self.spatial_lr_scale = spatial_lr_scale
        num = positions.shape[0]

        fused_point_cloud = positions.float().cuda()
        offsets = torch.zeros((num, self.n_offsets, 3)).float().cuda()
        anchors_feat = torch.zeros((num, self.feat_dim)).float().cuda()

        dist2 = torch.clamp_min(distCUDA2(fused_point_cloud).float().cuda(), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 6)

        rots = torch.zeros((num, 4), device="cuda")
        rots[:, 0] = 1
        opacities = inverse_sigmoid(0.1 * torch.ones((num, 1), dtype=torch.float, device="cuda"))

        self._anchor = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._offset = nn.Parameter(offsets.requires_grad_(True))
        self._anchor_feat = nn.Parameter(anchors_feat.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(False))
        self._opacity = nn.Parameter(opacities.requires_grad_(False))
        self.max_radii2D = torch.zeros((self.get_anchor.shape[0]), device="cuda")
        print(f"create_from_positions: {num} anchors")

    def save_optimizer_state(self, path):
        if not hasattr(self, "optimizer") or self.optimizer is None:
            return
        d = {
            "optimizer": self.optimizer.state_dict(),
            "spatial_lr_scale": self.spatial_lr_scale,
        }
        torch.save(d, os.path.join(path, "optimizer.pth"))

    def save_mlp_checkpoints(self, path, mode="split"):
        # upstream makes only its parent
        mkdir_p(path)
        super().save_mlp_checkpoints(path, mode)


# upstream's Scene fills the model through this: layer_0/ is where it is saved, and the point cloud seeds layer 1
class _SetupModel:
    def __init__(self, gaussians):
        self._gaussians = gaussians
        self.initial_point_cloud = None

    def __getattr__(self, name):
        return getattr(self._gaussians, name)

    def create_from_pcd(self, pcd, spatial_lr_scale):
        self.initial_point_cloud = pcd
        self._gaussians.create_from_pcd(pcd, spatial_lr_scale)

    def load_ply_sparse_gaussian(self, path):
        iteration_dir, name = os.path.split(path)
        self._gaussians.load_ply_sparse_gaussian(os.path.join(iteration_dir, "layer_0", name))

    def load_mlp_checkpoints(self, path):
        self._gaussians.load_mlp_checkpoints(os.path.join(path, "layer_0"))


class Scene(_UpstreamScene):
    def __init__(self, args, gaussians, **kw):
        setup = _SetupModel(gaussians)
        super().__init__(args, setup, **kw)
        self.gaussians = gaussians
        if not self.loaded_iter:
            self.initial_point_cloud = setup.initial_point_cloud

    def save(self, iteration, layer=0):
        layer_dir = os.path.join(self.model_path, "point_cloud",
                                 f"iteration_{iteration}", f"layer_{layer}")
        os.makedirs(layer_dir, exist_ok=True)
        self.gaussians.save_ply(os.path.join(layer_dir, "point_cloud.ply"))
        self.gaussians.save_mlp_checkpoints(layer_dir)
        if hasattr(self.gaussians, "save_optimizer_state"):
            self.gaussians.save_optimizer_state(layer_dir)


def _get_mlp_layers(mlp):
    sd = mlp.state_dict()
    return sd["0.weight"], sd["0.bias"], sd["2.weight"], sd["2.bias"]


def _color_activation_id(mlp_color):
    last = list(mlp_color.named_modules())[-1][1]
    name = getattr(last, "original_name", type(last).__name__)
    return {"Sigmoid": 0, "Tanh": 1, "_ShiftedSigmoid": 2}.get(name, 0)


def _check_supported(pc, w1):
    off = [n for n in ("use_feat_bank", "add_opacity_dist", "add_cov_dist", "add_color_dist")
           if getattr(pc, n, False)]
    if getattr(pc, "appearance_dim", 0) > 0:
        off.insert(0, "appearance_dim > 0")
    if off:
        raise RuntimeError("the N-layer kernel does not implement " + ", ".join(off))
    k = int(pc.n_offsets)
    need = layer_kernel_bytes(int(pc.feat_dim), k, int(w1.shape[0]))
    if need > LAYER_KERNEL_BYTES:
        raise RuntimeError(
            f"feat_dim={pc.feat_dim}, n_offsets={k}: the N-layer kernel needs {need} B of "
            f"shared memory and can have {LAYER_KERNEL_BYTES} B (the defaults 32 and 10 need 28344 B)")


# in the kernel's order
def _layer_tensors(pc):
    cache = getattr(pc, "_layer_cache", None)
    if cache is None:
        opacity, color, cov = (_get_mlp_layers(mlp) for mlp in (pc.mlp_opacity, pc.mlp_color, pc.mlp_cov))
        _check_supported(pc, opacity[0])
        tensors = [pc.get_anchor, pc._anchor_feat, pc._offset, pc.get_scaling, pc.get_rotation]
        for w1, b1, w2, b2 in (opacity, color, cov):
            tensors += [w1.t().contiguous(), b1, w2.t().contiguous(), b2]
        cache = tensors, _color_activation_id(pc.mlp_color)
        pc._layer_cache = cache
    return cache


# Each layer over bg_color, their sum onto base_image. l0_kind: the splats of L0, by a name of
# cuda/n_layers.cu; kernel_size is for "mip" only.
def render_n_layers(viewpoint_camera, l0, layers, bg_color, dataset, base_image=None,
                    l0_tensors=(), sh_degree=0, l0_kind="gaussian", kernel_size=0.0):
    owner = layers[0] if l0 is None else l0
    workspace = getattr(owner, "_n_layers_workspace", None)
    if workspace is None:
        workspace = owner._n_layers_workspace = _C.NLayersWorkspace()
    tensors = [_layer_tensors(pc) for pc in layers]
    with torch.no_grad():
        return _C.rasterize_n_layers(
            workspace, bg_color, torch.empty(0) if base_image is None else base_image,
            l0_kind, list(l0_tensors), int(sh_degree), kernel_size,
            [t for t, _ in tensors], [activation for _, activation in tensors],
            dataset.sigmoid_scale,
            viewpoint_camera.world_view_transform,
            viewpoint_camera.full_proj_transform,
            viewpoint_camera.camera_center,
            math.tan(viewpoint_camera.FoVx * 0.5),
            math.tan(viewpoint_camera.FoVy * 0.5),
            int(viewpoint_camera.image_height), int(viewpoint_camera.image_width),
        )


def generate_neural_gaussians(viewpoint_camera, pc : GaussianModel, visible_mask=None, is_training=False):
    if visible_mask is None:
        visible_mask = torch.ones(pc.get_anchor.shape[0], dtype=torch.bool, device = pc.get_anchor.device)

    feat = pc._anchor_feat[visible_mask]
    anchor = pc.get_anchor[visible_mask]
    grid_offsets = pc._offset[visible_mask]
    grid_scaling = pc.get_scaling[visible_mask]

    ob_view = anchor - viewpoint_camera.camera_center
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    ob_view = ob_view / ob_dist

    if pc.use_feat_bank:
        cat_view = torch.cat([ob_view, ob_dist], dim=1)

        bank_weight = pc.get_featurebank_mlp(cat_view).unsqueeze(dim=1)

        feat = feat.unsqueeze(dim=-1)
        feat = feat[:,::4, :1].repeat([1,4,1])*bank_weight[:,:,:1] + \
            feat[:,::2, :1].repeat([1,2,1])*bank_weight[:,:,1:2] + \
            feat[:,::1, :1]*bank_weight[:,:,2:]
        feat = feat.squeeze(dim=-1)

    cat_local_view = torch.cat([feat, ob_view, ob_dist], dim=1)
    cat_local_view_wodist = torch.cat([feat, ob_view], dim=1)
    if pc.appearance_dim > 0:
        camera_indicies = torch.ones_like(cat_local_view[:,0], dtype=torch.long, device=ob_dist.device) * viewpoint_camera.uid
        appearance = pc.get_appearance(camera_indicies)

    if pc.add_opacity_dist:
        neural_opacity = pc.get_opacity_mlp(cat_local_view)
    else:
        neural_opacity = pc.get_opacity_mlp(cat_local_view_wodist)

    neural_opacity = neural_opacity.reshape([-1, 1])
    mask = (neural_opacity>0.0)
    mask = mask.view(-1)

    opacity = neural_opacity[mask]

    if pc.appearance_dim > 0:
        if pc.add_color_dist:
            color = pc.get_color_mlp(torch.cat([cat_local_view, appearance], dim=1))
        else:
            color = pc.get_color_mlp(torch.cat([cat_local_view_wodist, appearance], dim=1))
    else:
        if pc.add_color_dist:
            color = pc.get_color_mlp(cat_local_view)
        else:
            color = pc.get_color_mlp(cat_local_view_wodist)
    color = color.reshape([anchor.shape[0]*pc.n_offsets, 3])

    if pc.add_cov_dist:
        scale_rot = pc.get_cov_mlp(cat_local_view)
    else:
        scale_rot = pc.get_cov_mlp(cat_local_view_wodist)
    scale_rot = scale_rot.reshape([anchor.shape[0]*pc.n_offsets, 7])

    offsets = grid_offsets.view([-1, 3])

    mask_idx = mask.nonzero(as_tuple=True)[0]
    anchor_idx = mask_idx // pc.n_offsets
    scaling_repeat = grid_scaling.index_select(0, anchor_idx)
    repeat_anchor = anchor.index_select(0, anchor_idx)
    color = color.index_select(0, mask_idx)
    scale_rot = scale_rot.index_select(0, mask_idx)
    offsets = offsets.index_select(0, mask_idx)

    scaling = scaling_repeat[:,3:] * torch.sigmoid(scale_rot[:,:3])
    rot = pc.rotation_activation(scale_rot[:,3:7])

    offsets = offsets * scaling_repeat[:,:3]
    xyz = repeat_anchor + offsets

    if is_training:
        return xyz, color, opacity, scaling, rot, neural_opacity, mask
    else:
        return xyz, color, opacity, scaling, rot


def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, visible_mask=None, retain_grad=False, override_color=None):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!

    """
    is_training = pc.get_color_mlp.training

    if is_training:
        xyz, color, opacity, scaling, rot, neural_opacity, mask = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=True)
    else:
        xyz, color, opacity, scaling, rot = generate_neural_gaussians(viewpoint_camera, pc, visible_mask, is_training=False)

    if override_color is not None:
        color = override_color

    screenspace_points = torch.zeros_like(xyz, dtype=pc.get_anchor.dtype, requires_grad=True, device="cuda") + 0
    if retain_grad:
        try:
            screenspace_points.retain_grad()
        except:
            pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=1,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = (GaussianRasterizerFast if pipe.accelerate else GaussianRasterizer)(raster_settings=raster_settings)

    rendered_image, radii = rasterizer(
        means3D = xyz,
        means2D = screenspace_points,
        shs = None,
        colors_precomp = color,
        opacities = opacity,
        scales = scaling,
        rotations = rot,
        cov3D_precomp = None)

    if is_training:
        return {"render": rendered_image,
                "viewspace_points": screenspace_points,
                "visibility_filter" : radii > 0,
                "radii": radii,
                "selection_mask": mask,
                "neural_opacity": neural_opacity,
                "color": color,
                "scaling": scaling,
                }
    else:
        return {"render": rendered_image,
                "viewspace_points": screenspace_points,
                "visibility_filter" : radii > 0,
                "radii": radii,
                }


_prefilter_fast = with_globals(_upstream.prefilter_voxel, GaussianRasterizer=GaussianRasterizerFast)


def prefilter_voxel(viewpoint_camera, pc, pipe, *args, **kw):
    fn = _prefilter_fast if pipe.accelerate else _upstream.prefilter_voxel
    return fn(viewpoint_camera, pc, pipe, *args, **kw)


def prefilter_voxel_combined(viewpoint_camera, gaussians_list, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0):
    if not gaussians_list:
        return []

    anchor_counts = [pc.get_anchor.shape[0] for pc in gaussians_list]

    all_anchors = torch.cat([pc.get_anchor for pc in gaussians_list], dim=0)
    all_scales = torch.cat([pc.get_scaling for pc in gaussians_list], dim=0)
    all_rotations = torch.cat([pc.get_rotation for pc in gaussians_list], dim=0)

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=1,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
    )
    rasterizer = (GaussianRasterizerFast if pipe.accelerate else GaussianRasterizer)(raster_settings=raster_settings)

    if pipe.compute_cov3D_python:
        masks = []
        for pc in gaussians_list:
            cov3D = pc.get_covariance(scaling_modifier)
            radii = rasterizer.visible_filter(means3D=pc.get_anchor, scales=None, rotations=None, cov3D_precomp=cov3D)
            masks.append(radii > 0)
        return masks

    radii_pure = rasterizer.visible_filter(
        means3D=all_anchors,
        scales=all_scales[:, :3],
        rotations=all_rotations,
    )
    combined_mask = radii_pure > 0

    masks = []
    offset = 0
    for count in anchor_counts:
        masks.append(combined_mask[offset:offset + count])
        offset += count
    return masks
