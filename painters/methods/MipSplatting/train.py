"""The original train.py of Mip-Splatting with our changes: --mode vanilla, and the L0 of --mode painters."""
import torch
from random import randint
from bases.MipSplatting.utils.loss_utils import l1_loss, ssim as upstream_ssim
from painters.methods.MipSplatting.model import GaussianModel, Scene, render
from bases.MipSplatting.utils.general_utils import safe_state
from tqdm import tqdm
from argparse import ArgumentParser
from bases.MipSplatting import arguments

from painters.args import l0_params
from painters.kernels import ssim_loss_for
from painters.residual.arguments import ParamGroup
from painters.residual.joint import L0, run_residual
from painters.run_io import TrainClock, save_and_test
from painters.train import painter_main

def training(dataset, opt, pipe, args, tb_writer):
    ssim = ssim_loss_for(args.mode, upstream_ssim)
    first_iter = 0
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    trainCameras = scene.getTrainCameras().copy()

    gaussians.compute_3D_filter(cameras=trainCameras)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    clock = TrainClock()
    clock.start()
    for iteration in range(first_iter, opt.iterations + 1):        
        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        render_pkg = render(viewpoint_cam, gaussians, pipe, background, kernel_size=dataset.kernel_size)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()

        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        loss.backward()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
                if tb_writer:
                    tb_writer.add_scalar("L0/l1_loss", Ll1.item(), iteration)
                    tb_writer.add_scalar("L0/total_loss", loss.item(), iteration)
                    tb_writer.add_scalar("L0/n_points", gaussians.get_xyz.shape[0], iteration)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            save_and_test(args, iteration, clock, scene, scene.save,
                          lambda view: render(view, gaussians, pipe, background, kernel_size=dataset.kernel_size)["render"], tb_writer)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                    gaussians.compute_3D_filter(cameras=trainCameras)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if iteration % 100 == 0 and iteration > opt.densify_until_iter:
                if iteration < opt.iterations - 100:
                    # don't update in the end of training
                    gaussians.compute_3D_filter(cameras=trainCameras)
        
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

    return gaussians, scene, clock.elapsed()

def training_vanilla(args, dataset, opt, pipe, logger, tb_writer):
    _, scene, train_time = training(*l0_params(args, args.iterations, arguments, ("kernel_size",)), args, tb_writer)
    print("\n[ITER {}] Saving Gaussians".format(args.iterations))
    scene.save(args.iterations)
    return {"l0_sec": train_time}

class JointParams(ParamGroup):
    def __init__(self, parser):
        self.l0_xyz_lr_scale = -1.0
        self.l0_feature_lr_scale = -1.0
        self.l0_opacity_lr_scale = -1.0
        self.l0_scaling_lr_scale = -1.0
        self.l0_rotation_lr_scale = -1.0
        super().__init__(parser, "MipSplatting Joint Parameters")

class Layer0(L0):
    tag = "Mip"

    def train(self, iterations, tb_writer):
        return training(*l0_params(self.args, iterations, arguments, ("kernel_size",)), self.args, tb_writer)

    def render(self, view, background, override_color=None):
        return render(view, self.gaussians, self.pipe, background, kernel_size=self.args.kernel_size,
                      override_color=override_color)["render"]

def training_painters(args, dataset, opt, pipe, logger, tb_writer):
    return run_residual(Layer0(args, dataset, pipe, logger), opt, tb_writer)

def extra_args(parser):
    parser.add_argument("--kernel_size", type=float, default=arguments.ModelParams(ArgumentParser())._kernel_size)

def main():
    painter_main(
        "MipSplatting", joint_params_cls=JointParams, safe_state=safe_state, extra_args=extra_args,
        training_vanilla=training_vanilla, training_painters=training_painters)
