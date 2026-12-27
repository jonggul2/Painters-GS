"""The original train.py of 3DGS with our changes: --mode vanilla, and the L0 of --mode painters."""
import torch
from random import randint
from bases.GaussianSplatting.utils.loss_utils import l1_loss
from painters.methods.GaussianSplatting.model import GaussianModel, Scene, render
from bases.GaussianSplatting.utils.general_utils import safe_state
from tqdm import tqdm
from bases.GaussianSplatting import arguments
from fused_ssim import fused_ssim

from painters.args import l0_params
from painters.residual.arguments import ParamGroup
from painters.residual.joint import L0, run_residual
from painters.run_io import TrainClock, save_and_test
from painters.train import painter_main

def training(dataset, opt, pipe, args, tb_writer):
    first_iter = 0
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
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
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)

        # Render
        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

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
                          lambda view: render(view, gaussians, pipe, background)["render"], tb_writer)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

    return gaussians, scene, clock.elapsed()

def training_vanilla(args, dataset, opt, pipe, logger, tb_writer):
    _, scene, train_time = training(*l0_params(args, args.iterations, arguments), args, tb_writer)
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
        super().__init__(parser, "GaussianSplatting Joint Parameters")

class Layer0(L0):
    tag = "GS"

    def train(self, iterations, tb_writer):
        return training(*l0_params(self.args, iterations, arguments), self.args, tb_writer)

    def render(self, view, background, override_color=None):
        return render(view, self.gaussians, self.pipe, background, override_color=override_color)["render"]

    def step(self):
        self.gaussians.exposure_optimizer.step()
        self.gaussians.exposure_optimizer.zero_grad(set_to_none = True)
        super().step()

def training_painters(args, dataset, opt, pipe, logger, tb_writer):
    pipe.antialiasing = False   # an option of 3DGS only
    return run_residual(Layer0(args, dataset, pipe, logger), opt, tb_writer)

def main():
    painter_main(
        "GaussianSplatting", joint_params_cls=JointParams, safe_state=safe_state,
        training_vanilla=training_vanilla, training_painters=training_painters)
