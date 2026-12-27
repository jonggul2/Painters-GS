import os
import shutil
import sys

import numpy as np
import torch
import torchvision
from PIL import Image

from painters.residual.model import render_n_layers
from bases.IBGS.color_aggregation_network import ColorFusionResidualNet
from bases.IBGS.scene.gaussian_model import GaussianModel
from painters.methods.IBGS.model import Scene
from painters.methods.IBGS.train import l0_params, render_l0

WARMUP_VIEWS = None   # all views: torch.compile and its autotune end before the timing


# torch.compile looks for /bin/x86_64-conda-linux-gnu-c++, which does not exist
def _setup_inductor_compiler():
    def _find(*names):
        envbin = os.path.join(sys.prefix, "bin")
        cand = []
        for n in names:
            cand.append(os.path.join(envbin, n))
            w = shutil.which(n)
            if w:
                cand.append(w)
        for c in cand:
            if c and os.path.exists(c):
                return c
        return None

    cc = _find("x86_64-conda-linux-gnu-cc", "cc", "gcc")
    cxx = _find("x86_64-conda-linux-gnu-c++", "c++", "g++")
    if cc:
        os.environ["CC"] = cc
    if cxx:
        os.environ["CXX"] = cxx
    inc = os.path.join(sys.prefix, "include")
    if os.path.isdir(inc):
        os.environ["CPATH"] = inc + (":" + os.environ["CPATH"] if os.environ.get("CPATH") else "")
    try:
        from torch._inductor import config as _ind_cfg
        if cxx:
            _ind_cfg.cpp.cxx = (None, cxx)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch._dynamo as _dynamo
        _dynamo.config.suppress_errors = True
    except Exception:  # noqa: BLE001
        pass
    print(f"[IBGS.render] inductor compiler: CC={os.environ.get('CC')} "
          f"CXX={os.environ.get('CXX')} (suppress_errors=on)", file=sys.stderr, flush=True)


# as the original: it warps from JPEG copies of the training images
def _jpg_roundtrip_train_cams(scene, model_path, iteration):
    misc = os.path.join(model_path, f"test_time_data/ours_{iteration}/images")
    os.makedirs(misc, exist_ok=True)
    for idx, view in enumerate(scene.getTrainCameras()):
        jpg_path = os.path.join(misc, f"{view.image_name}.jpg")
        torchvision.utils.save_image(view.original_image, jpg_path)
        arr = np.array(Image.open(jpg_path))
        if arr.max() > 1.0:
            arr = arr / 255.0
        rt = torch.from_numpy(arr).float().permute(2, 0, 1).cuda()
        # the camera's image is a slice of that list: keep the ground truth apart
        view.original_image = view.original_image.to("cpu", copy=True)
        scene.original_image_list[idx] = rt
    print(f"[IBGS.render] jpg-roundtripped {len(scene.getTrainCameras())} train cams -> {misc}")


def load(dataset, iteration):
    model_path = dataset.model_path
    dataset, opt, pipe, sub_args = l0_params(dataset, iteration)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, sub_args, load_iteration=iteration, shuffle=False)
    color_net = None
    # a Layer 0 saved before the ColorNet starts to train goes without it, as in the training-time test
    joint = os.path.isdir(f"{model_path}/point_cloud/iteration_{iteration}/layer_1")
    if opt.use_color_aggregation and (joint or iteration >= opt.start_color_aggregation_iter):
        cam0 = scene.getTrainCameras()[0]
        color_net = ColorFusionResidualNet(
            height=int(cam0.image_height * opt.residual_resolution_scale),
            width=int(cam0.image_width * opt.residual_resolution_scale),
            feat_aggregate_mode=opt.feat_aggregate_mode).cuda()
        cn_path = f"{model_path}/color_aggregate_checkpoint/{iteration}/color_aggregation_network.pth"
        color_net.load_state_dict(torch.load(cn_path, weights_only=False))
        color_net.eval()
        _setup_inductor_compiler()
        color_net = torch.compile(color_net, mode="max-autotune")
    scene.app_model = None
    scene.color_net = color_net
    scene.color_net_opt = None
    scene.pipe = pipe
    scene.opt = opt
    scene.sub_args = sub_args
    scene.learnt_normal = opt.learnt_normal
    scene.nb_src_frames = opt.number_src_frames
    scene.buffer_length = opt.buffer_length
    scene.depth_error_threshold = opt.depth_error_threshold
    _jpg_roundtrip_train_cams(scene, model_path, iteration)
    gaussians.scene = scene
    return gaussians, scene


def render(view, gaussians, layers, pipeline, background, dataset):
    scene = gaussians.scene
    scene.pipe.accelerate = scene.pipe.ours_render = pipeline.accelerate
    image, _ = render_l0(view, gaussians, scene, no_grad=True, do_find_closest_frame=True,
                         do_render_src_depth=True, return_depth_normal=False)
    if layers:
        return render_n_layers(view, None, layers, background, dataset, base_image=image.contiguous().float())
    return torch.clamp(image, 0.0, 1.0)
