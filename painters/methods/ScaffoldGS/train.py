"""The original train.py of Scaffold-GS with our changes: --mode vanilla. In --mode painters the same
loop trains both layers, Layer 1 from --joint_start_iter on."""
import torch
from random import randint
from bases.ScaffoldGS.utils.loss_utils import l1_loss, ssim as upstream_ssim
from painters.residual.model import GaussianModel, Scene, prefilter_voxel, prefilter_voxel_combined, render
from bases.ScaffoldGS.utils.general_utils import get_expon_lr_func, safe_state
from tqdm import tqdm

from painters.kernels import fused_ssim_wrapper, ssim_loss_for
from painters.residual.joint_lr import l0_scale
from painters.residual.arguments import ParamGroup
from painters.residual.l1_init import build_layer1_shell, neural_contributions, seed_l1_anchors
from painters.residual.prune import contrib_prune_layer, prune_iter
from painters.run_io import TrainClock, save_and_test
from painters.schedule import make_layer1_opt
from painters.train import painter_main

def training(dataset, opt, pipe, args, logger, tb_writer):
    ssim = ssim_loss_for(args.mode, upstream_ssim)
    first_iter = 0
    dataset_name = args.source_path.split('/')[-1]
    gaussians = GaussianModel(dataset.feat_dim, dataset.n_offsets, dataset.voxel_size, dataset.update_depth, dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank, 
                              dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist)
    scene = Scene(dataset, gaussians, shuffle=False)
    gaussians.training_setup(opt)

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    clock = TrainClock()
    clock.start()
    for iteration in range(first_iter, opt.iterations + 1):        
        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == args.debug_from:
            pipe.debug = True
        
        voxel_visible_mask = prefilter_voxel(viewpoint_cam, gaussians, pipe,background)
        retain_grad = (iteration < opt.update_until and iteration >= 0)
        render_pkg = render(viewpoint_cam, gaussians, pipe, background, visible_mask=voxel_visible_mask, retain_grad=retain_grad)
        
        image, viewspace_point_tensor, visibility_filter, offset_selection_mask, radii, scaling, opacity = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["selection_mask"], render_pkg["radii"], render_pkg["scaling"], render_pkg["neural_opacity"]

        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)

        ssim_loss = (1.0 - ssim(image, gt_image))
        scaling_reg = scaling.prod(dim=1).mean()
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * ssim_loss + opt.lambda_scaling_reg*scaling_reg

        loss.backward()
        
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, dataset_name, iteration, Ll1, loss, iter_start.elapsed_time(iter_end) if tb_writer else 0.0)
            save_and_test(args, iteration, clock, scene, scene.save,
                          lambda view: render(view, gaussians, pipe, background, visible_mask=prefilter_voxel(view, gaussians, pipe, background))["render"], tb_writer)
            if iteration == opt.iterations:
                logger.info("\n[ITER {}] Saving Gaussians".format(iteration))
                with clock.exclude():
                    scene.save(iteration)
            
            # densification
            if iteration < opt.update_until and iteration > opt.start_stat:
                # add statis
                gaussians.training_statis(viewspace_point_tensor, opacity, visibility_filter, offset_selection_mask, voxel_visible_mask)
                
                # densification
                if iteration > opt.update_from and iteration % opt.update_interval == 0:
                    gaussians.adjust_anchor(check_interval=opt.update_interval, success_threshold=opt.success_threshold, grad_threshold=opt.densify_grad_threshold, min_opacity=opt.min_opacity)
            elif iteration == opt.update_until:
                del gaussians.opacity_accum
                del gaussians.offset_gradient_accum
                del gaussians.offset_denom
                torch.cuda.empty_cache()
                    
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

    return gaussians, scene, clock.elapsed()

def training_report(tb_writer, dataset_name, iteration, Ll1, loss, elapsed):
    if tb_writer:
        tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar(f'{dataset_name}/train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar(f'{dataset_name}/iter_time', elapsed, iteration)

def training_vanilla(args, dataset, opt, pipe, logger, tb_writer):
    return {"l0_sec": training(dataset, opt, pipe, args, logger, tb_writer)[2]}

class JointParams(ParamGroup):
    def __init__(self, parser):
        self.l0_anchor_lr_scale = -1.0
        self.l0_offset_lr_scale = -1.0
        self.l0_feature_lr_scale = -1.0
        self.l0_opacity_lr_scale = -1.0
        self.l0_scaling_lr_scale = -1.0
        self.l0_rotation_lr_scale = -1.0
        self.l0_mlp_opacity_lr_scale = -1.0
        self.l0_mlp_cov_lr_scale = -1.0
        self.l0_mlp_color_lr_scale = -1.0
        super().__init__(parser, "ScaffoldGS Joint Parameters")

def scale_lr(dataset, opt, gaussians):
    scales = {group: l0_scale(dataset, f"l0_{name}_lr_scale") for group, name in (
        ("anchor", "anchor"), ("offset", "offset"), ("anchor_feat", "feature"), ("opacity", "opacity"),
        ("scaling", "scaling"), ("rotation", "rotation"), ("mlp_opacity", "mlp_opacity"),
        ("mlp_cov", "mlp_cov"), ("mlp_color", "mlp_color"))}
    for param_group in gaussians.optimizer.param_groups:
        param_group["lr"] = param_group["lr"] * scales.get(param_group["name"], dataset.l0_lr_scale)
    spatial_lr_scale = gaussians.spatial_lr_scale
    gaussians.anchor_scheduler_args = get_expon_lr_func(
        lr_init=opt.position_lr_init * spatial_lr_scale * scales["anchor"], lr_final=opt.position_lr_final * spatial_lr_scale * scales["anchor"],
        lr_delay_mult=opt.position_lr_delay_mult, max_steps=opt.position_lr_max_steps)
    gaussians.offset_scheduler_args = get_expon_lr_func(
        lr_init=opt.offset_lr_init * spatial_lr_scale * scales["offset"], lr_final=opt.offset_lr_final * spatial_lr_scale * scales["offset"],
        lr_delay_mult=opt.offset_lr_delay_mult, max_steps=opt.offset_lr_max_steps)
    gaussians.mlp_opacity_scheduler_args = get_expon_lr_func(
        lr_init=opt.mlp_opacity_lr_init * scales["mlp_opacity"], lr_final=opt.mlp_opacity_lr_final * scales["mlp_opacity"],
        lr_delay_mult=opt.mlp_opacity_lr_delay_mult, max_steps=opt.mlp_opacity_lr_max_steps)
    gaussians.mlp_cov_scheduler_args = get_expon_lr_func(
        lr_init=opt.mlp_cov_lr_init * scales["mlp_cov"], lr_final=opt.mlp_cov_lr_final * scales["mlp_cov"],
        lr_delay_mult=opt.mlp_cov_lr_delay_mult, max_steps=opt.mlp_cov_lr_max_steps)
    gaussians.mlp_color_scheduler_args = get_expon_lr_func(
        lr_init=opt.mlp_color_lr_init * scales["mlp_color"], lr_final=opt.mlp_color_lr_final * scales["mlp_color"],
        lr_delay_mult=opt.mlp_color_lr_delay_mult, max_steps=opt.mlp_color_lr_max_steps)
    return scales

def make_layer1(dataset, opt, scene, gaussians, pipe, background, logger):
    layer1 = build_layer1_shell(dataset, scene)
    population, contributions = neural_contributions(gaussians, scene, pipe, background, opt.lambda_dssim)
    seed_l1_anchors(layer1, scene, dataset, population, contributions, logger)
    layer1.training_setup(opt)
    return layer1

def drop_densify_buffers(gaussians):
    for name in ("opacity_accum", "offset_gradient_accum", "offset_denom"):
        if hasattr(gaussians, name):
            delattr(gaussians, name)
    torch.cuda.empty_cache()

def training_painters(args, dataset, opt, pipe, logger, tb_writer):
    dataset_name = args.source_path.split('/')[-1]
    gaussians = GaussianModel(dataset.feat_dim, dataset.n_offsets, dataset.voxel_size, dataset.update_depth, dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank, 
                              dataset.appearance_dim, dataset.ratio, dataset.add_opacity_dist, dataset.add_cov_dist, dataset.add_color_dist)
    scene = Scene(dataset, gaussians, shuffle=False)
    gaussians.training_setup(opt)

    l0_iters = dataset.joint_start_iter - 1
    joint_iters = opt.iterations - dataset.joint_start_iter
    layer1 = None
    layer1_opt = make_layer1_opt(opt, max_steps=joint_iters, update_until=int(dataset.l1_update_until))
    l1_prune_iter = l0_iters + prune_iter(layer1_opt, joint_iters) if dataset.l1_prune_ratio > 0.0 else None

    def layers():
        return [gaussians] + ([layer1] if layer1 is not None else [])

    def save(iteration):
        for i, pc in enumerate(layers()):
            scene.gaussians = pc
            scene.save(iteration, layer=i)

    def render_layers(view):
        masks = prefilter_voxel_combined(view, layers(), pipe, background)
        return sum(render(view, pc, pipe, background, visible_mask=mask)["render"] for pc, mask in zip(layers(), masks))

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(0, opt.iterations), desc="Training progress")
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    update_until = opt.update_until
    clock = TrainClock()
    clock.start()
    for iteration in range(1, opt.iterations + 1):
        if iteration == dataset.joint_start_iter:
            # Layer 0 stops growing, Layer 1 starts
            drop_densify_buffers(gaussians)
            update_until = dataset.joint_start_iter
            scales = scale_lr(dataset, opt, gaussians)
            logger.info(f"[ScaffoldGS Joint] spawning L1 at iter {iteration} (l0_lr_scale={dataset.l0_lr_scale}; "
                        f"layer1_max_steps={joint_iters}; layer1_update_until={layer1_opt.update_until})")
            logger.info(f"[ScaffoldGS Joint] per-component scales: {scales}")
            with clock.exclude():
                layer1 = make_layer1(dataset, layer1_opt, scene, gaussians, pipe, background, logger)

        iter_start.record()

        gaussians.update_learning_rate(iteration)
        if layer1 is not None:
            layer1.update_learning_rate(iteration - l0_iters)

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == args.debug_from:
            pipe.debug = True

        if layer1 is None:
            voxel_visible_masks = [prefilter_voxel(viewpoint_cam, gaussians, pipe, background)]
        else:
            voxel_visible_masks = prefilter_voxel_combined(viewpoint_cam, layers(), pipe, background)
        # (model, options, its own iteration, end of its densification, anchors in view)
        active = list(zip(layers(), (opt, layer1_opt), (iteration, iteration - l0_iters), (update_until, layer1_opt.update_until), voxel_visible_masks))
        render_pkgs = [render(viewpoint_cam, pc, pipe, background, visible_mask=mask, retain_grad=pc_iter < pc_until)
                       for pc, _, pc_iter, pc_until, mask in active]
        image = render_pkgs[0]["render"]
        if layer1 is not None:
            image = image + render_pkgs[1]["render"]

        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)

        ssim_loss = (1.0 - fused_ssim_wrapper(image, gt_image))
        scaling_regs = [render_pkg["scaling"].prod(dim=1).mean()
                        for (_, _, pc_iter, pc_until, _), render_pkg in zip(active, render_pkgs) if pc_iter <= pc_until]
        scaling_reg = sum(scaling_regs) if scaling_regs else torch.tensor(0.0, device="cuda")
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * ssim_loss + opt.lambda_scaling_reg*scaling_reg

        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, dataset_name, iteration, Ll1, loss, iter_start.elapsed_time(iter_end) if tb_writer else 0.0)
            save_and_test(args, iteration, clock, scene, save, render_layers, tb_writer)

            # densification
            for (pc, pc_opt, pc_iter, pc_until, mask), render_pkg in zip(active, render_pkgs):
                if pc_iter < pc_until and pc_iter > pc_opt.start_stat:
                    # add statis
                    pc.training_statis(render_pkg["viewspace_points"], render_pkg["neural_opacity"], render_pkg["visibility_filter"], render_pkg["selection_mask"], mask)

                    # densification
                    if pc_iter > pc_opt.update_from and pc_iter % pc_opt.update_interval == 0:
                        pc.adjust_anchor(check_interval=pc_opt.update_interval, success_threshold=pc_opt.success_threshold, grad_threshold=pc_opt.densify_grad_threshold, min_opacity=pc_opt.min_opacity)
                elif pc_iter == pc_until and pc is gaussians:
                    drop_densify_buffers(gaussians)

            # Optimizer step
            if iteration < opt.iterations:
                for pc in layers():
                    pc.optimizer.step()
                    pc.optimizer.zero_grad(set_to_none = True)
                if layer1 is not None and iteration == l1_prune_iter:
                    contrib_prune_layer(layer1, scene, pipe, background, dataset.l1_prune_ratio, logger=logger, tag="ScaffoldGS-joint")

    train_time = clock.elapsed()
    save(opt.iterations)
    return {"l0_sec": train_time}

def main():
    painter_main(
        "ScaffoldGS", joint_params_cls=JointParams, safe_state=safe_state,
        training_vanilla=training_vanilla, training_painters=training_painters)
