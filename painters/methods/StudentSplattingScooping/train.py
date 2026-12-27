"""The original train.py of Student Splatting and Scooping with our changes: --mode vanilla, and the L0 of --mode painters."""
import os
import torch
from random import randint
from bases.StudentSplattingScooping.utils.loss_utils import l1_loss, ssim as upstream_ssim
from painters.methods.StudentSplattingScooping.model import Scene_nt, NTModel, render
from bases.StudentSplattingScooping.utils.general_utils import safe_state, op_sigmoid
from tqdm import tqdm
from bases.StudentSplattingScooping import arguments
from bases.StudentSplattingScooping.scene.nt_model import build_scaling_rotation

from painters.args import l0_params
from painters.loader import ROOT
from painters.kernels import ssim_loss_for
from painters.residual.joint_lr import apply_joint_lr_scaling
from painters.residual.arguments import ParamGroup
from painters.residual.joint import L0, run_residual
from painters.run_io import TrainClock, save_and_test
from painters.train import painter_main

CONFIGS = os.path.join(ROOT, "bases", "StudentSplattingScooping", "configs")
KNOB_DEFAULTS = {"cap_max": -1, "init_type": "sfm", "nu_degree": 10.0, "C_burnin": 5e5, "C": 1e2,
                 "burnin_iterations": 7000, "opacity_threshold": 0.005, "opacity_reg": 0.01, "scale_reg": 0.01}

def training(dataset, opt, pipe, args, tb_writer):
    ssim = ssim_loss_for(args.mode, upstream_ssim)
    first_iter = 0
    primitives = NTModel(dataset.sh_degree, dataset.nu_degree)
    scene = Scene_nt(dataset, primitives)
    """
    NOTE: 
    This part of code is tricky,
    the setting for learning rate is different with first and second order optimizer.
    For second order optimizer, the real learning rate is approximately lr^2.
    We are adjusting suitable learning rate for our second order optimizer here.
    This is made based on real learning rate (base_lr * spatial_lr_scale) of Train scene from Tanks&Temples dataset.
    The '0.001226442339330813' is the base_lr we want for start,
    and the '1.226630619638022e-05' is the base_lr we at the end.
    """
    train_scene_scale = 7.45176315307617
    opt.position_lr_init = pow(0.001226442339330813*primitives.spatial_lr_scale/train_scene_scale, 0.5)/primitives.spatial_lr_scale
    opt.position_lr_final = pow(1.226630619638022e-05*primitives.spatial_lr_scale/train_scene_scale, 0.5)/primitives.spatial_lr_scale

    C_burnin = dataset.C_burnin
    C = dataset.C
    burnin_iterations = dataset.burnin_iterations

    primitives.training_setup(opt, C_burnin, C, burnin_iterations)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    clock = TrainClock()
    clock.start()

    for iteration in range(first_iter, opt.iterations + 1):        
        xyz_lr = primitives.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            primitives.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        else:
            viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, primitives, pipe, bg)
        image = render_pkg["render"]

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

        loss = loss + args.opacity_reg * torch.abs(primitives.get_opacity).mean()
        loss = loss + args.scale_reg * torch.abs(primitives.get_scaling).mean()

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
                    tb_writer.add_scalar("L0/n_points", primitives.get_xyz.shape[0], iteration)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            save_and_test(args, iteration, clock, scene, scene.save,
                          lambda view: render(view, primitives, pipe, background)["render"], tb_writer)

            # Optimizer step
            if iteration < opt.iterations:
                # NOTE: SGHMC optimization
                sig = (op_sigmoid(1 - torch.abs(primitives.get_opacity)))

                L = build_scaling_rotation(primitives.get_scaling, primitives.get_rotation)
                actual_covariance = L @ L.transpose(1, 2)

                primitives.optimizer.step(sig=sig.detach(), cov=actual_covariance.detach())
                primitives.optimizer.zero_grad(set_to_none = True)

            if iteration < opt.densify_until_iter and iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                dead_mask = (primitives.get_opacity < dataset.opacity_threshold).squeeze(-1)
                dead_mask2 = (primitives.get_opacity > -dataset.opacity_threshold).squeeze(-1)
                dead_mask =  torch.logical_and(dead_mask, dead_mask2)
                
                primitives.recycle_components(dead_mask=dead_mask)
                primitives.add_components(cap_max=args.cap_max)

                torch.cuda.empty_cache()

    return primitives, scene, clock.elapsed()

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
        self.l0_degree_lr_scale = -1.0
        self.l0_recycle = True
        super().__init__(parser, "SSS Joint Parameters")
        parser.add_argument("--no_l0_recycle", dest="l0_recycle", action="store_false")

class Layer0(L0):
    tag = "SSS"
    lr_names = L0.lr_names + ("deg",)

    def train(self, iterations, tb_writer):
        return training(*l0_params(self.args, iterations, arguments, KNOB_DEFAULTS), self.args, tb_writer)

    def scale_lr(self):
        return apply_joint_lr_scaling(self.gaussians, self.dataset, extra=(("degree", "l0_degree_lr_scale"),))

    def render(self, view, background, override_color=None):
        return render(view, self.gaussians, self.pipe, background, override_color=override_color)["render"]

    def extra_loss(self, loss, gt_image, iteration):
        loss = loss + self.args.opacity_reg * torch.abs(self.gaussians.get_opacity).mean()
        loss = loss + self.args.scale_reg * torch.abs(self.gaussians.get_scaling).mean()
        return loss

    def step(self):
        primitives = self.gaussians
        sig = (op_sigmoid(1 - torch.abs(primitives.get_opacity)))

        L = build_scaling_rotation(primitives.get_scaling, primitives.get_rotation)
        actual_covariance = L @ L.transpose(1, 2)

        primitives.optimizer.step(sig=sig.detach(), cov=actual_covariance.detach())
        primitives.optimizer.zero_grad(set_to_none = True)

    def after_step(self, iteration):
        args, primitives = self.args, self.gaussians
        if self.dataset.l0_recycle and iteration % args.l0_recycle_interval == 0:
            if self.dataset.l0_options.get("densify_from_iter", 0) < self.l0_iters + iteration < args.l0_recycle_until:
                dead_mask = (primitives.get_opacity < args.opacity_threshold).squeeze(-1)
                dead_mask2 = (primitives.get_opacity > -args.opacity_threshold).squeeze(-1)
                dead_mask =  torch.logical_and(dead_mask, dead_mask2)

                primitives.recycle_components(dead_mask=dead_mask)
                primitives.add_components(cap_max=args.cap_max)

def training_painters(args, dataset, opt, pipe, logger, tb_writer):
    return run_residual(Layer0(args, dataset, pipe, logger), opt, tb_writer)

def extra_args(parser):
    parser.add_argument("--base_config", type=str, default=None)
    parser.add_argument("--cap_max", type=int, default=None)
    parser.add_argument("--init_type", type=str, default=None)
    parser.add_argument("--nu_degree", type=float, default=None)
    parser.add_argument("--C_burnin", type=float, default=None)
    parser.add_argument("--C", type=float, default=None)
    parser.add_argument("--burnin_iterations", type=int, default=None)
    parser.add_argument("--opacity_threshold", type=float, default=None)
    parser.add_argument("--opacity_reg", type=float, default=None)
    parser.add_argument("--scale_reg", type=float, default=None)
    parser.add_argument("--l0_recycle_interval", type=int, default=100)
    parser.add_argument("--l0_recycle_until", type=int, default=10**9)

def post_parse(args):
    for k, default in KNOB_DEFAULTS.items():
        if getattr(args, k) is None:
            setattr(args, k, default)
    if args.cap_max == -1:
        raise SystemExit(f"[train] --cap_max: this scene has none in {CONFIGS}; "
                         f"give --cap_max or a --base_config with it.")

def main():
    painter_main(
        "StudentSplattingScooping", joint_params_cls=JointParams, safe_state=safe_state,
        extra_args=extra_args, post_parse=post_parse, config_dir=CONFIGS,
        training_vanilla=training_vanilla, training_painters=training_painters)
