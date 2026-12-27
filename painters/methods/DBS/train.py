"""The original train.py of Deformable Beta Splatting with our changes: --mode vanilla, and the L0 of --mode painters."""
import os
import torch
from random import randint
from types import SimpleNamespace

from bases.DBS.utils.loss_utils import l1_loss
from fused_ssim import fused_ssim
from painters.methods.DBS.model import Scene, BetaModel, render
from bases.DBS.utils.general_utils import safe_state
from tqdm import tqdm
from argparse import ArgumentParser
from bases.DBS.arguments import ModelParams, OptimizationParams
from bases.DBS.scene.beta_model import build_scaling_rotation

from painters.args import cli_has, l0_argv, set_l0_options
from painters.kernels import use_our_kernel
from painters.residual.joint import L0, run_residual
from painters.run_io import TrainClock, save_and_test
from painters.train import painter_main

CONFIGS = os.path.join(os.path.dirname(__file__), "configs")
KNOB_DEFAULTS = {"cap_max": 1_000_000, "init_type": "sfm", "sb_number": 2,
                 "noise_lr": 5e4, "scale_reg": 0.01, "opacity_reg": 0.01}

def training(args, pipe, run_args, tb_writer):
    first_iter = 0
    beta_model = BetaModel(args.sh_degree, args.sb_number)
    scene = Scene(args, beta_model)
    beta_model.training_setup(args)

    bg_color = [1, 1, 1] if args.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    viewpoint_stack = None
    ema_loss_for_log = 0.0

    if args.cap_max < beta_model._xyz.shape[0]:
        print(
            f"Warning: cap_max ({args.cap_max}) is smaller than the number of points initialized ({beta_model._xyz.shape[0]}). Resetting cap_max to the number of points initialized."
        )
        args.cap_max = beta_model._xyz.shape[0]
    progress_bar = tqdm(
        range(first_iter, args.iterations), desc="Training progress"
    )
    clock = TrainClock()
    clock.start()
    for iteration in range(first_iter + 1, args.iterations + 1):
        xyz_lr = beta_model.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            beta_model.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        beta_model.background = (
            torch.rand((3), device="cuda") if args.random_background else background
        )
        render_pkg = beta_model.render(viewpoint_cam, pipe=pipe)
        image = render_pkg["render"]

        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - args.lambda_dssim) * Ll1 + args.lambda_dssim * (
            1.0 - fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        )
        if args.densify_from_iter < iteration < args.densify_until_iter:
            loss += args.opacity_reg * torch.abs(beta_model.get_opacity).mean()
            loss += args.scale_reg * torch.abs(beta_model.get_scaling).mean()

        loss.backward()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            progress_bar.set_postfix(
                {
                    "Iter": iteration,
                    "Loss": f"{ema_loss_for_log:.7f}",
                    "Beta": f"{beta_model._beta.mean().item():.2f}",
                }
            )
            progress_bar.update(1)
            if tb_writer and iteration % 10 == 0:
                tb_writer.add_scalar("L0/l1_loss", Ll1.item(), iteration)
                tb_writer.add_scalar("L0/total_loss", loss.item(), iteration)
                tb_writer.add_scalar("L0/n_points", beta_model.get_xyz.shape[0], iteration)

            save_and_test(run_args, iteration, clock, scene, lambda iteration: save_l0(args.model_path, iteration, beta_model),
                          lambda view: render(view, beta_model, background, pipe=pipe)["render"], tb_writer)

            if (
                iteration < args.densify_until_iter
                and iteration > args.densify_from_iter
                and iteration % args.densification_interval == 0
            ):
                dead_mask = (beta_model.get_opacity <= 0.005).squeeze(-1)
                beta_model.relocate_gs(dead_mask=dead_mask)
                beta_model.add_new_gs(cap_max=args.cap_max)

                L = build_scaling_rotation(
                    beta_model.get_scaling, beta_model.get_rotation
                )
                actual_covariance = L @ L.transpose(1, 2)

                noise = (
                    torch.randn_like(beta_model._xyz)
                    * (torch.pow(1 - beta_model.get_opacity, 100))
                    * args.noise_lr
                    * xyz_lr
                )
                noise = torch.bmm(actual_covariance, noise.unsqueeze(-1)).squeeze(-1)
                beta_model._xyz.add_(noise)

            beta_model.optimizer.step()
            beta_model.optimizer.zero_grad(set_to_none=True)

    progress_bar.close()
    return beta_model, scene, clock.elapsed()

def save_l0(model_path, iteration, beta_model):
    layer_dir = os.path.join(model_path, "point_cloud", f"iteration_{iteration}", "layer_0")
    os.makedirs(layer_dir, exist_ok=True)
    beta_model.save_ply(os.path.join(layer_dir, "point_cloud.ply"))

def l0_params(args, iterations):
    parser = ArgumentParser(description="Training script parameters")
    ModelParams(parser), OptimizationParams(parser)
    l0_args = set_l0_options(parser.parse_args(l0_argv(args, iterations, skip=("sh_degree",))), args)
    for k in ("sh_degree", *KNOB_DEFAULTS):
        setattr(l0_args, k, getattr(args, k))
    return l0_args, SimpleNamespace(accelerate=use_our_kernel(args.mode))

def training_vanilla(args, dataset, opt, pipe, logger, tb_writer):
    beta_model, _, train_time = training(*l0_params(args, args.iterations), args, tb_writer)
    print("\n[ITER {}] Saving Gaussians".format(args.iterations))
    save_l0(args.model_path, args.iterations, beta_model)
    return {"l0_sec": train_time}

class Layer0(L0):
    tag = "DBS"

    def train(self, iterations, tb_writer):
        return training(*l0_params(self.args, iterations), self.args, tb_writer)

    def scale_lr(self):
        beta_model = self.gaussians
        beta_model.optimizer.zero_grad(set_to_none=True)
        scale = self.dataset.l0_lr_scale
        self.logger.info(f"[DBS Joint] L0 LR scale = {scale}")
        if scale != 1.0:
            for group in beta_model.optimizer.param_groups:
                group["lr"] = group["lr"] * scale
            l0_scheduler = beta_model.xyz_scheduler_args
            beta_model.xyz_scheduler_args = lambda step: l0_scheduler(step) * scale

    def start(self, joint_iters):
        self.l0_args, _ = l0_params(self.args, self.args.iterations)
        n_points = self.gaussians._xyz.shape[0]
        if self.l0_args.cap_max < n_points:
            self.logger.info(f"Warning: cap_max ({self.l0_args.cap_max}) < current points ({n_points}); resetting cap_max.")
            self.l0_args.cap_max = n_points

    def update_lr(self, iteration):
        self.g_iter = self.l0_iters + iteration
        self.xyz_lr = self.gaussians.update_learning_rate(self.g_iter)

        if self.g_iter % 1000 == 0:
            self.gaussians.oneupSHdegree()

    def render(self, view, background, override_color=None):
        return render(view, self.gaussians, background, override_color=override_color, pipe=self.pipe)["render"]

    def extra_loss(self, loss, gt_image, iteration):
        if self.l0_args.densify_from_iter < self.g_iter < self.l0_args.densify_until_iter:
            loss = loss + self.l0_args.opacity_reg * torch.abs(self.gaussians.get_opacity).mean()
            loss = loss + self.l0_args.scale_reg * torch.abs(self.gaussians.get_scaling).mean()
        return loss

    def step(self):
        beta_model, l0_args = self.gaussians, self.l0_args
        if (
            self.g_iter < l0_args.densify_until_iter
            and self.g_iter > l0_args.densify_from_iter
            and self.g_iter % l0_args.densification_interval == 0
        ):
            dead_mask = (beta_model.get_opacity <= 0.005).squeeze(-1)
            beta_model.relocate_gs(dead_mask=dead_mask)
            beta_model.add_new_gs(cap_max=l0_args.cap_max)

            L = build_scaling_rotation(
                beta_model.get_scaling, beta_model.get_rotation
            )
            actual_covariance = L @ L.transpose(1, 2)

            noise = (
                torch.randn_like(beta_model._xyz)
                * (torch.pow(1 - beta_model.get_opacity, 100))
                * l0_args.noise_lr
                * self.xyz_lr
            )
            noise = torch.bmm(actual_covariance, noise.unsqueeze(-1)).squeeze(-1)
            beta_model._xyz.add_(noise)

        super().step()

    def save(self, iteration):
        save_l0(self.args.model_path, iteration, self.gaussians)

def training_painters(args, dataset, opt, pipe, logger, tb_writer):
    return run_residual(Layer0(args, dataset, pipe, logger), opt, tb_writer)

def extra_args(parser):
    parser.add_argument("--base_config", type=str, default=None)
    parser.add_argument("--cap_max", type=int, default=None)
    parser.add_argument("--init_type", type=str, default=None)
    parser.add_argument("--sb_number", type=int, default=None)
    parser.add_argument("--noise_lr", type=float, default=None)
    parser.add_argument("--scale_reg", type=float, default=None)
    parser.add_argument("--opacity_reg", type=float, default=None)

def post_parse(args):
    for k, default in KNOB_DEFAULTS.items():
        if getattr(args, k) is None:
            setattr(args, k, default)
    if not cli_has("--sh_degree"):
        args.sh_degree = 0

def main():
    painter_main(
        "DBS", safe_state=safe_state,
        extra_args=extra_args, post_parse=post_parse, config_dir=CONFIGS,
        training_vanilla=training_vanilla, training_painters=training_painters)
