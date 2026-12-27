"""The original train.py of 3DGS-MCMC with our changes: --mode vanilla, and the L0 of --mode painters."""
import os
import torch
from random import randint
from bases.MCMC3DGS.utils.loss_utils import l1_loss, ssim as upstream_ssim
from painters.methods.MCMC3DGS.model import GaussianModel, Scene, render
from bases.MCMC3DGS.utils.general_utils import safe_state
from tqdm import tqdm
from bases.MCMC3DGS import arguments
from bases.MCMC3DGS.scene.gaussian_model import build_scaling_rotation

from painters.args import l0_params
from painters.loader import ROOT
from painters.kernels import ssim_loss_for
from painters.residual.arguments import ParamGroup
from painters.residual.joint import L0, run_residual
from painters.run_io import TrainClock, save_and_test
from painters.train import painter_main

CONFIGS = os.path.join(ROOT, "bases", "MCMC3DGS", "configs")
KNOB_DEFAULTS = {"cap_max": -1, "init_type": "sfm", "noise_lr": 5e5, "scale_reg": 0.01, "opacity_reg": 0.01}

def training(dataset, opt, pipe, args, tb_writer):
    ssim = ssim_loss_for(args.mode, upstream_ssim)
    first_iter = 0
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    clock = TrainClock()
    clock.start()

    for iteration in range(first_iter, opt.iterations + 1):        
        xyz_lr = gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        else:
            viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
        image = render_pkg["render"]

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

        loss = loss + args.opacity_reg * torch.abs(gaussians.get_opacity).mean()
        loss = loss + args.scale_reg * torch.abs(gaussians.get_scaling).mean()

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

            if iteration < opt.densify_until_iter and iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                dead_mask = (gaussians.get_opacity <= 0.005).squeeze(-1)
                gaussians.relocate_gs(dead_mask=dead_mask)
                gaussians.add_new_gs(cap_max=args.cap_max)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

                L = build_scaling_rotation(gaussians.get_scaling, gaussians.get_rotation)
                actual_covariance = L @ L.transpose(1, 2)

                def op_sigmoid(x, k=100, x0=0.995):
                    return 1 / (1 + torch.exp(-k * (x - x0)))
                
                noise = torch.randn_like(gaussians._xyz) * (op_sigmoid(1- gaussians.get_opacity))*args.noise_lr*xyz_lr
                noise = torch.bmm(actual_covariance, noise.unsqueeze(-1)).squeeze(-1)
                gaussians._xyz.add_(noise)

    return gaussians, scene, clock.elapsed()

def training_vanilla(args, dataset, opt, pipe, logger, tb_writer):
    _, scene, train_time = training(*l0_params(args, args.iterations, arguments, KNOB_DEFAULTS), args, tb_writer)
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
        self.l0_relocate = True
        super().__init__(parser, "MCMC3DGS Joint Parameters")
        parser.add_argument("--no_l0_relocate", dest="l0_relocate", action="store_false")

class Layer0(L0):
    tag = "MCMC3DGS"

    def train(self, iterations, tb_writer):
        return training(*l0_params(self.args, iterations, arguments, KNOB_DEFAULTS), self.args, tb_writer)

    def start(self, joint_iters):
        typed = self.dataset.l0_options
        self.densify_from = typed.get("densify_from_iter", self.l0_iters + 500) - self.l0_iters
        self.densify_until = max(int(joint_iters * 5 / 6), self.densify_from + 1)
        if "densify_until_iter" in typed:
            self.densify_until = typed["densify_until_iter"] - self.l0_iters
        self.densify_interval = typed.get("densification_interval", 100)

    def update_lr(self, iteration):
        self.xyz_lr = self.gaussians.update_learning_rate(self.l0_iters + iteration)

    def render(self, view, background, override_color=None):
        return render(view, self.gaussians, self.pipe, background, override_color=override_color)["render"]

    def extra_loss(self, loss, gt_image, iteration):
        loss = loss + self.args.opacity_reg * torch.abs(self.gaussians.get_opacity).mean()
        loss = loss + self.args.scale_reg * torch.abs(self.gaussians.get_scaling).mean()
        return loss

    def after_step(self, iteration):
        args, gaussians = self.args, self.gaussians
        L = build_scaling_rotation(gaussians.get_scaling, gaussians.get_rotation)
        actual_covariance = L @ L.transpose(1, 2)

        def op_sigmoid(x, k=100, x0=0.995):
            return 1 / (1 + torch.exp(-k * (x - x0)))

        noise = torch.randn_like(gaussians._xyz) * (op_sigmoid(1- gaussians.get_opacity))*args.noise_lr*self.xyz_lr
        noise = torch.bmm(actual_covariance, noise.unsqueeze(-1)).squeeze(-1)
        gaussians._xyz.add_(noise)

        if self.dataset.l0_relocate and self.densify_from < iteration < self.densify_until and iteration % self.densify_interval == 0:
            dead_mask = (gaussians.get_opacity <= 0.005).squeeze(-1)
            gaussians.relocate_gs(dead_mask=dead_mask)
            gaussians.add_new_gs(cap_max=args.cap_max)

def training_painters(args, dataset, opt, pipe, logger, tb_writer):
    return run_residual(Layer0(args, dataset, pipe, logger), opt, tb_writer)

def extra_args(parser):
    parser.add_argument("--base_config", type=str, default=None)
    parser.add_argument("--cap_max", type=int, default=None)
    parser.add_argument("--init_type", type=str, default=None)
    parser.add_argument("--noise_lr", type=float, default=None)
    parser.add_argument("--scale_reg", type=float, default=None)
    parser.add_argument("--opacity_reg", type=float, default=None)

def post_parse(args):
    for k, default in KNOB_DEFAULTS.items():
        if getattr(args, k) is None:
            setattr(args, k, default)
    if args.cap_max == -1:
        raise SystemExit(f"[train] --cap_max: this scene has none in {CONFIGS}; "
                         f"give --cap_max or a --base_config with it.")

def main():
    painter_main(
        "MCMC3DGS", joint_params_cls=JointParams, safe_state=safe_state,
        extra_args=extra_args, post_parse=post_parse, config_dir=CONFIGS,
        training_vanilla=training_vanilla, training_painters=training_painters)
