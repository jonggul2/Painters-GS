import torch
import numpy as np
import os
from tqdm import tqdm
from os import makedirs
import torchvision
from argparse import ArgumentParser, Namespace

from bases.GaussianSplatting.utils.general_utils import safe_state
from painters.cfg_args import load_cfg_args
from painters.kernels import use_our_kernel
from painters.registry import add_model_path, base_names, import_entry
from painters.residual.l1_init import build_layer1_shell
from painters.run_io import read_json, write_json


def layer_path(dataset, iteration, layer):
    return os.path.join(dataset.model_path, "point_cloud", "iteration_{}".format(iteration), "layer_{}".format(layer))

def render_set(model_path, name, iteration, views, gaussians, layers, pipeline, background, dataset, render):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        rendering = render(view, gaussians, layers, pipeline, background, dataset)
        gt = view.original_image[0:3, :, :]

        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

# the first 5 views are dropped
def measure_fps(views, gaussians, layers, pipeline, background, dataset, render, warmup):
    for view in views[:warmup]:
        render(view, gaussians, layers, pipeline, background, dataset)
    times = []
    for view in views:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        rendering = render(view, gaussians, layers, pipeline, background, dataset)
        end.record()
        rendering.cpu()
        times.append(start.elapsed_time(end) / 1000)
    return 1.0 / np.mean(times[5:] or times)

def render_sets(dataset, iteration, pipeline, skip_train, load, render, warmup):
    with torch.no_grad():
        finished = iteration in (-1, dataset.iterations)
        iteration = dataset.iterations if finished else iteration
        layer1_path = layer_path(dataset, iteration, 1)
        if not os.path.isdir(os.path.dirname(layer1_path)):
            raise SystemExit("[render] no such folder: " + os.path.dirname(layer1_path))
        gaussians, scene = load(dataset, iteration)
        if skip_train and not scene.getTestCameras():
            raise SystemExit("[render] {} has no test views to render: it was trained without --eval. Use --render_train "
                             "to see the training views, or train it with --eval.".format(dataset.model_path))

        layers = []
        if dataset.mode == "painters" and (finished or os.path.isdir(layer1_path)):  # none before the joint phase
            layer1 = build_layer1_shell(dataset, scene)
            layer1.load_ply_sparse_gaussian(os.path.join(layer1_path, "point_cloud.ply"))
            layer1.load_mlp_checkpoints(layer1_path)
            layer1.eval()
            layers.append(layer1)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", iteration, scene.getTrainCameras(), gaussians, layers, pipeline, background, dataset, render)

        if scene.getTestCameras():
             fps = measure_fps(scene.getTestCameras(), gaussians, layers, pipeline, background, dataset, render, warmup)
             print("Test FPS: {:.2f}".format(fps))
             if finished:
                 results_path = os.path.join(dataset.model_path, "results.json")
                 write_json(results_path, {**read_json(results_path), "FPS": {"test_fps": fps}}, indent=True)
             render_set(dataset.model_path, "test", iteration, scene.getTestCameras(), gaussians, layers, pipeline, background, dataset, render)

def main():
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters", allow_abbrev=False)
    add_model_path(parser, dest="model_path")
    parser.add_argument("--source_path", "-s")
    parser.add_argument("--base", choices=base_names())
    parser.add_argument("--mode", choices=["painters", "vanilla"])
    parser.add_argument("--gpu", default="-1")
    parser.add_argument("--iteration", default=-1, type=int)
    train = parser.add_mutually_exclusive_group()
    train.add_argument("--skip_train", action="store_true")
    train.add_argument("--render_train", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    dataset = load_cfg_args(args.model_path)
    method = import_entry(args.base or dataset.base, "render")
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    dataset.model_path = args.model_path
    dataset.source_path = os.path.abspath(args.source_path or dataset.source_path)
    dataset.mode = args.mode or dataset.mode
    dataset.render_train = args.render_train
    if not os.path.isdir(dataset.source_path):
        raise SystemExit("[render] no such data folder: {}; -s can point to its new place.".format(dataset.source_path))
    pipeline = Namespace(compute_cov3D_python=False, convert_SHs_python=False, debug=False, antialiasing=False,
                         accelerate=use_our_kernel(dataset.mode))

    render_sets(dataset, args.iteration, pipeline, not args.render_train, method.load, method.render,
                getattr(method, "WARMUP_VIEWS", 1))
