"""The original train.py of ResGS with our changes: --mode vanilla, and the L0 of --mode painters."""
import torch
from random import randint
from bases.ResGS.utils.loss_utils import l1_loss, ssim as upstream_ssim
from painters.methods.ResGS.model import Scene, GaussianModel, render
from bases.ResGS.utils.general_utils import get_expon_lr_func, safe_state
from tqdm import tqdm
from bases.ResGS import arguments
from bases.ResGS.arguments import OptimizationParams

from painters.args import l0_params
from painters.kernels import ssim_loss_for
from painters.residual.joint_lr import l0_scale
from painters.residual.arguments import ParamGroup
from painters.residual.joint import L0, run_residual
from painters.run_io import TrainClock, save_and_test
from painters.train import painter_main

def loss_fn(image, gt_image, lambda_dssim, ssim):
    Ll1 = l1_loss(image, gt_image)
    ssim_loss = (1.0 - ssim(image, gt_image))
    loss = (1.0 - lambda_dssim) * Ll1 + lambda_dssim * ssim_loss
    return Ll1, ssim_loss, loss

def get_change_split_iter (last_change_iter, next_change_iter, stage_split):
    return (next_change_iter - last_change_iter) // stage_split

def training(dataset, opt:OptimizationParams, pipe, args, tb_writer):
    ssim = ssim_loss_for(args.mode, upstream_ssim)
    first_iter = 0
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, shuffle=False, resolution_scales=opt.resolution_scales, resize_to_orig=opt.resize_to_original)
    gaussians.training_setup(opt)
    max_level = len(opt.resolution_scales)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    change_iter = opt.change_iter
    warm_up_iter = 0
    update_value = opt.stage_hr_factor**(1.0/opt.stage_split)
    cur_level = 1
    last_change_iter = opt.update_from
    next_change_iter = change_iter[0]
    change_split_level_iter = get_change_split_iter(last_change_iter, next_change_iter, opt.stage_split)

    clock = TrainClock()
    clock.start()
    for iteration in range(first_iter, opt.iterations + 1):
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()

        cur_pop_id=randint(0, len(viewpoint_stack)-1)

        # Render
        is_densify_iter = (iteration > opt.update_from and iteration % opt.update_interval == 0)
        viewpoint_cam=viewpoint_stack.pop(cur_pop_id)

        render_pkg=render(viewpoint_cam, gaussians, pipe, background)
        image,viewspace_point_tensor,visibility_filter=render_pkg["render"],render_pkg["viewspace_points"],render_pkg["visibility_filter"]
        gt_image=viewpoint_cam.original_image.cuda()


        # Calculate loss
        Ll1, ssim_loss, image_loss=loss_fn(image, gt_image, opt.lambda_dssim, ssim)
        loss=image_loss
        loss.backward()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * image_loss.item() + 0.6 * ema_loss_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}",
                                          })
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

            # densification
            if iteration < opt.update_until and iteration > opt.start_stat and (warm_up_iter==0):
                # add statis
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                # densification
                if is_densify_iter:
                    gaussians.adjust_gaussian(opt.densify_grad_threshold, update_value,opt.min_opacity, cur_stage=cur_level
                                              ,opacity_reduce_weight=opt.opacity_reduce_weight, residual_split_scale_div=opt.residual_split_scale_div)


            if iteration in change_iter:
                scene.up_one_resolution()
                warm_up_iter=opt.warm_up_iter
                if scene.cur_resolution != max_level-1:
                    next_change_iter = change_iter[scene.cur_resolution]
                    last_change_iter = change_iter[scene.cur_resolution-1] + warm_up_iter
                else:
                    next_change_iter = opt.update_until
                    last_change_iter = change_iter[scene.cur_resolution-1] + warm_up_iter
                cur_level = opt.stage_split*(scene.cur_resolution) + 1
                change_split_level_iter = get_change_split_iter(last_change_iter, next_change_iter, opt.stage_split)
                viewpoint_stack = scene.getTrainCameras().copy()
                scene.clear_image()

            if  scene.cur_resolution!=0 and opt.use_opacity_reduce and iteration < opt.prune_until:
                if iteration % opt.opacity_reduce_interval == 0:
                    if iteration >= opt.update_until:
                        gaussians.prune_opacity(opt.min_opacity)
                    gaussians.reduce_opacity()

            elif iteration == opt.update_until:
                del gaussians.xyz_gradient_accum
                del gaussians.denom
                del gaussians.xyz_gradient_accum_abs
                torch.cuda.empty_cache()
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if warm_up_iter != 0:
                warm_up_iter-=1
            if change_split_level_iter != 0 and warm_up_iter == 0 and iteration > opt.update_from and iteration < opt.update_until:
                change_split_level_iter-=1
                if change_split_level_iter == 0:
                    cur_level+=1
                    change_split_level_iter = get_change_split_iter(last_change_iter, next_change_iter, opt.stage_split)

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
        self.l0_opacity_reduce = True
        self.l0_op_reduce_interval = 250
        self.l0_op_prune_until = 26_500
        self.l0_op_min_opacity = 0.01
        self.l0_op_reduce_factor = 0.8
        super().__init__(parser, "ResGS Joint Parameters")
        parser.add_argument("--no_l0_opacity_reduce", dest="l0_opacity_reduce", action="store_false")

class Layer0(L0):
    tag = "ResGS"

    def train(self, iterations, tb_writer):
        gaussians, scene, train_time = training(*l0_params(self.args, iterations, arguments), self.args, tb_writer)
        # A joint phase that starts before the last change_iter would train on downscaled images.
        while scene.isNotLastStage:
            scene.up_one_resolution()
            scene.clear_image()
        return gaussians, scene, train_time

    def scale_lr(self):
        gaussians, typed = self.gaussians, self.dataset.l0_options
        s_xyz, s_feat, s_op, s_scl, s_rot = (
            l0_scale(self.dataset, f"l0_{k}_lr_scale") for k in ("xyz", "feature", "opacity", "scaling", "rotation"))
        scales = {"pts_f_dc": s_feat, "pts_f_rest": s_feat, "pts_opacity": s_op, "pts_scaling": s_scl, "pts_rotation": s_rot}
        for group in gaussians.optimizer.param_groups:
            if group["name"] in scales:
                group["lr"] = group["lr"] * scales[group["name"]]
        gaussians.xyz_scheduler_args = get_expon_lr_func(
            lr_init=typed.get("position_lr_init", 0.000128) * gaussians.spatial_lr_scale * s_xyz,
            lr_final=typed.get("position_lr_final", 0.00000128) * gaussians.spatial_lr_scale * s_xyz,
            lr_delay_mult=0.01, max_steps=typed.get("position_lr_max_steps", 30_000))
        return s_xyz, s_feat, s_op, s_scl, s_rot

    def render(self, view, background, override_color=None):
        return render(view, self.gaussians, self.pipe, background, override_color=override_color)["render"]

    def after_step(self, iteration):
        dataset = self.dataset
        if dataset.l0_opacity_reduce and iteration % dataset.l0_op_reduce_interval == 0:
            if self.l0_iters + iteration < dataset.l0_op_prune_until:
                self.gaussians.prune_opacity(dataset.l0_op_min_opacity)
                self.gaussians.reduce_opacity(factor=dataset.l0_op_reduce_factor)

def training_painters(args, dataset, opt, pipe, logger, tb_writer):
    return run_residual(Layer0(args, dataset, pipe, logger), opt, tb_writer)

def main():
    painter_main(
        "ResGS", joint_params_cls=JointParams, safe_state=safe_state,
        training_vanilla=training_vanilla, training_painters=training_painters)
