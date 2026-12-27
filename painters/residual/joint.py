from random import randint

import torch
from tqdm import tqdm

from painters.kernels import fused_ssim_wrapper
from painters.residual.joint_lr import apply_joint_lr_scaling
from painters.residual.l1_init import make_layer1
from painters.residual.model import prefilter_voxel, render as render_l1
from painters.residual.prune import contrib_prune_layer, prune_iter
from painters.run_io import TrainClock, save_and_test, save_layer1
from painters.schedule import l1_growth_end, make_layer1_opt, resolve_phase_iters
from bases.ScaffoldGS.utils.loss_utils import l1_loss


class L0:
    """What the joint phase needs from a method. `iteration` counts from the start of the joint phase."""
    tag = ""
    lr_names = ("xyz", "feat", "op", "scl", "rot")
    clamp_seed_image = True

    def __init__(self, args, dataset, pipe, logger):
        self.args, self.dataset, self.pipe, self.logger = args, dataset, pipe, logger
        self.gaussians = self.scene = self.l0_iters = None

    def train(self, iterations, tb_writer):
        """-> gaussians, scene, seconds"""
        raise NotImplementedError

    def scale_lr(self):
        return apply_joint_lr_scaling(self.gaussians, self.dataset)

    def start(self, joint_iters):
        pass

    def update_lr(self, iteration):
        self.gaussians.update_learning_rate(self.l0_iters + iteration)

    def render(self, view, background, override_color=None):
        raise NotImplementedError

    def joint_render(self, view, background):
        return self.render(view, background)

    def extra_loss(self, loss, gt_image, iteration):
        return loss

    def step(self):
        self.gaussians.optimizer.step()
        self.gaussians.optimizer.zero_grad(set_to_none = True)

    def after_step(self, iteration):
        pass

    def save(self, iteration):
        self.scene.save(iteration)


def set_on_iteration(layer0, layer1, opt, background, tb_writer):
    def render(view):
        mask = prefilter_voxel(view, layer1, layer0.pipe, background)
        return (layer0.render(view, background)
                + render_l1(view, layer1, layer0.pipe, background, visible_mask=mask)["render"])

    def save(iteration):
        layer0.save(iteration)
        save_layer1(layer0.args.model_path, iteration, layer1)
        layer0.logger.info(f"[{layer0.tag} Joint] saved L0+L1 -> "
                           f"{layer0.args.model_path}/point_cloud/iteration_{iteration}/")

    opt.on_iteration = lambda iteration, clock: save_and_test(
        layer0.args, layer0.l0_iters + iteration, clock, layer0.scene, save, render, tb_writer)
    return save


def train_joint(layer0, layer1, opt, background, iterations, tb_writer=None):
    scene, dataset, pipe = layer0.scene, layer0.dataset, layer0.pipe
    ema_loss = 0.0
    prune_at = prune_iter(opt, iterations) if dataset.l1_prune_ratio > 0.0 else None

    viewpoint_stack = None
    progress_bar = tqdm(range(1, iterations + 1), desc=f"[{layer0.tag} Joint]")
    clock = TrainClock()
    clock.start()

    for iteration in range(1, iterations + 1):
        layer1.update_learning_rate(iteration)
        layer0.update_lr(iteration)

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        bg = torch.rand((3), device="cuda") if dataset.l0_options.get("random_background") else background
        base_img = layer0.joint_render(viewpoint_cam, bg)
        l1_mask = prefilter_voxel(viewpoint_cam, layer1, pipe, background)
        l1_pkg = render_l1(viewpoint_cam, layer1, pipe, background,
                           visible_mask=l1_mask, retain_grad=iteration < opt.update_until)
        image = base_img + l1_pkg["render"]
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        ssim_l = 1.0 - fused_ssim_wrapper(image, gt_image)
        scaling_reg = l1_pkg["scaling"].prod(dim=1).mean()
        loss = ((1.0 - opt.lambda_dssim) * Ll1
                + opt.lambda_dssim * ssim_l
                + opt.lambda_scaling_reg * scaling_reg)
        loss = layer0.extra_loss(loss, gt_image, iteration)
        loss.backward()

        with torch.no_grad():
            ema_loss = 0.4 * loss.item() + 0.6 * ema_loss
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss:.7f}"})
                progress_bar.update(10)
                if tb_writer is not None:
                    global_iteration = layer0.l0_iters + iteration
                    tb_writer.add_scalar("joint/l1_loss", Ll1.item(), global_iteration)
                    tb_writer.add_scalar("joint/total_loss", loss.item(), global_iteration)
                    tb_writer.add_scalar("joint/n_L0", layer0.gaussians.get_xyz.shape[0], global_iteration)
                    tb_writer.add_scalar("joint/n_L1_anchors",
                                         layer1.get_anchor.shape[0], global_iteration)
            if iteration == iterations:
                progress_bar.close()

            opt.on_iteration(iteration, clock)
            if iteration < opt.update_until and iteration > opt.start_stat:
                layer1.training_statis(
                    l1_pkg["viewspace_points"], l1_pkg["neural_opacity"],
                    l1_pkg["visibility_filter"], l1_pkg["selection_mask"], l1_mask)
                if iteration > opt.update_from and iteration % opt.update_interval == 0:
                    layer1.adjust_anchor(
                        check_interval=opt.update_interval,
                        success_threshold=opt.success_threshold,
                        grad_threshold=opt.densify_grad_threshold,
                        min_opacity=opt.min_opacity)

            if iteration < iterations:
                layer0.step()
                layer1.optimizer.step()
                layer1.optimizer.zero_grad(set_to_none=True)

                if iteration == prune_at:
                    contrib_prune_layer(layer1, scene, pipe, background, dataset.l1_prune_ratio,
                                        logger=layer0.logger, tag="joint")
                layer0.after_step(iteration)

    return clock.elapsed()


def run_residual(layer0, opt, tb_writer=None):
    args, dataset, logger = layer0.args, layer0.dataset, layer0.logger
    l0_iters, joint_iters = resolve_phase_iters(args, dataset.mode)
    background = torch.zeros(3, device="cuda")
    layer0.gaussians, layer0.scene, l0_sec = layer0.train(l0_iters, tb_writer)
    layer0.l0_iters = l0_iters
    torch.cuda.empty_cache()

    layer1_opt = make_layer1_opt(opt, max_steps=joint_iters, update_until=l1_growth_end(dataset))
    layer1_opt.iterations = joint_iters
    layer1 = make_layer1(layer0, layer1_opt, background)
    torch.cuda.empty_cache()

    scales = layer0.scale_lr()
    if scales is not None:
        logger.info(f"[{layer0.tag} Joint] LR scales "
                    + " ".join(f"{n}={s}" for n, s in zip(layer0.lr_names, scales)))
    save = set_on_iteration(layer0, layer1, layer1_opt, background, tb_writer)
    layer0.start(joint_iters)
    joint_sec = train_joint(layer0, layer1, layer1_opt, background, joint_iters, tb_writer)
    save(args.iterations)

    return {"l0_sec": l0_sec, "joint_sec": joint_sec}
