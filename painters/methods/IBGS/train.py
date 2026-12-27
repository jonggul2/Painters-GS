"""The original train.py of IBGS with our changes: --mode vanilla, and the L0 of --mode painters.
What the L0 needs besides its Gaussians (AppModel, ColorNet, options) is kept on `scene`."""
import os
import torch
import random
import numpy as np
from bases.IBGS.utils.loss_utils import l1_loss, ssim as upstream_ssim, compute_photometric_ssim
from painters.methods.IBGS.model import Scene, render
from bases.IBGS.scene import GaussianModel
from bases.IBGS.scene.app_model import AppModel
from bases.IBGS.utils.general_utils import get_expon_lr_func, safe_state
from tqdm import tqdm
from argparse import ArgumentParser
from bases.IBGS.arguments import ModelParams, PipelineParams, OptimizationParams
from bases.IBGS.color_aggregation_network import ColorFusionResidualNet, fuse_color

import contextlib
import logging
import torchvision
from PIL import Image
from torch.cuda.amp import autocast

from painters.args import l0_argv, set_l0_options
from painters.kernels import ssim_loss_for, use_our_kernel
from painters.residual.joint_lr import l0_scale
from painters.residual.arguments import ParamGroup
from painters.residual.joint import L0, run_residual
from painters.run_io import TrainClock, save_and_test
from painters.train import painter_main

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def training(dataset, opt, pipe, args, run_args, tb_writer):
    ssim = ssim_loss_for(run_args.mode, upstream_ssim)
    safe_state(True)
    setup_seed(24)
    first_iter = 0
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, args)
    gaussians.training_setup(opt)
    if run_args.mode == "painters":
        jpg_warp_sources(scene, args.model_path)

    app_model = AppModel()
    app_model.train()
    app_model.cuda()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_single_view_for_log = 0.0
    ema_multi_view_pho_for_log = 0.0
    first_iter += 1
    learnt_normal = opt.learnt_normal
    nb_src_frames = opt.number_src_frames
    buffer_length = opt.buffer_length
    depth_error_threshold = opt.depth_error_threshold
    photo_ssim_weight = opt.photo_ssim_weight
    photo_weight = opt.photo_weight
    if learnt_normal: opt.scale_loss_weight = 0

    # Create color aggregation network
    color_aggregation_network = None
    color_aggregation_optimizer = None
    if opt.use_color_aggregation:
        color_aggregation_network = ColorFusionResidualNet(
            height=int(scene.getTrainCameras()[0].image_height * opt.residual_resolution_scale),
            width=int(scene.getTrainCameras()[0].image_width * opt.residual_resolution_scale),
            feat_aggregate_mode=opt.feat_aggregate_mode,
        ).cuda()
        color_aggregation_optimizer = torch.optim.Adam(color_aggregation_network.parameters(), lr=0.001)
        os.makedirs(f"{args.model_path}/color_aggregate_checkpoint", exist_ok=True)

    scene.app_model = app_model
    scene.color_net = color_aggregation_network
    scene.color_net_opt = color_aggregation_optimizer
    scene.pipe = pipe
    scene.opt = opt
    scene.sub_args = args
    scene.learnt_normal = learnt_normal
    scene.nb_src_frames = nb_src_frames
    scene.buffer_length = buffer_length
    scene.depth_error_threshold = depth_error_threshold

    # Define training parameters.
    color_aggregate_iter_count = first_iter
    color_aggregate_burn_start = first_iter
    color_aggregate_burn_end = first_iter + opt.color_aggregate_burnin_steps

    # Main training loop
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    clock = TrainClock()
    clock.start()
    for iteration in range(first_iter, opt.iterations + 1):
        if iteration == opt.single_view_weight_from_iter:
            with torch.no_grad():
                gaussians._normal.copy_(gaussians.get_smallest_axis().data)

        if opt.use_color_aggregation and iteration in opt.color_aggregation_reduce_lr_iter:
            color_aggregation_optimizer.param_groups[0]['lr'] *= 0.5

        gaussians.update_learning_rate_offset(iteration)
        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        cam_idx = np.random.randint(0, len(viewpoint_stack))
        viewpoint_cam = viewpoint_stack.pop(cam_idx)

        gt_image = viewpoint_cam.original_image.cuda()
        if iteration > 1000 and opt.exposure_compensation:
            gaussians.use_app = True

        # Render
        bg = torch.rand((3), device="cuda") if opt.random_background else background
        render_pkg = render(viewpoint_cam, gaussians, scene, pipe, args, bg,
                            learnt_normal=learnt_normal, nb_src_frames=nb_src_frames, buffer_length=buffer_length, depth_error_threshold=depth_error_threshold,
                            app_model=app_model, render_geo=iteration>opt.single_view_weight_from_iter-len(scene.getTrainCameras())*2, 
                            return_depth_normal=iteration>opt.single_view_weight_from_iter-len(scene.getTrainCameras())*2)
        
        image, viewspace_point_tensor, visibility_filter, radii = \
            render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        
        # Cache the rendered depth
        if iteration>opt.single_view_weight_from_iter-len(scene.getTrainCameras())*2:
            scene.rendered_depth_list[scene.getTrainCameras().index(viewpoint_cam)] = render_pkg["median_intersected_depth"].detach().to(device=args.data_device)

        # Loss
        ssim_loss = (1.0 - ssim(image, gt_image))
        if render_pkg['app_image'] is not None and ssim_loss < 0.5: Ll1 = l1_loss(render_pkg['app_image'], gt_image)
        else: Ll1 = l1_loss(image, gt_image)
        image_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * ssim_loss

        # single-view loss
        normal_loss = torch.tensor(0.0).float().cuda()
        if iteration > opt.single_view_weight_from_iter:
            weight = opt.single_view_weight
            normal = render_pkg["rendered_normal"]
            depth_normal = render_pkg["median_intersected_depth_normal"]
            normal_loss1 = 0.4 * weight * (((depth_normal - normal)).abs().sum(0)).mean()
            normal_loss2 = 0.6 * weight * (1- ((depth_normal * normal).sum(0))).mean()
            normal_loss = (normal_loss1 + normal_loss2)

        # multi-view loss
        photometric_loss = torch.tensor(0.0).float().cuda()
        if iteration > opt.multi_view_weight_from_iter:
            warped_image = render_pkg['warped_image'].view(-1,3,viewpoint_cam.image_height,viewpoint_cam.image_width)
            warped_image = warped_image[:opt.nb_visible_src_frames]
            cam_feat = render_pkg['cam_feat'].view(-1,4,viewpoint_cam.image_height,viewpoint_cam.image_width)[:opt.nb_visible_src_frames]

            valid_mask = torch.sum(cam_feat, dim=1, keepdim=True) > 0 # nb_visible_src_frames 1 H W
            ref_image = gt_image.unsqueeze(0) # 1 3 H W
            
            masked_warped_image = valid_mask.float()*warped_image + (1-valid_mask.float())*ref_image

            if torch.sum(valid_mask)>0:
                photometric_ssim_loss = 1 - torch.stack([compute_photometric_ssim(ref_image[0], masked_warped_image[i], size_average=False).mean(0) for i in range(len(masked_warped_image))])
                photometric_ssim_loss = torch.sum(photometric_ssim_loss*valid_mask[:,0]) / torch.sum(valid_mask[:,0])
                photometric_l1_loss =  torch.abs(ref_image-masked_warped_image).mean(1)
                photometric_l1_loss = torch.sum(photometric_l1_loss*valid_mask[:,0]) / torch.sum(valid_mask[:,0])
                photometric_loss = ((1-photo_ssim_weight)*photometric_l1_loss + photo_ssim_weight*photometric_ssim_loss)
                photometric_loss = photometric_loss * photo_weight
                photometric_loss = photometric_loss.mean()

            else: photometric_loss = torch.tensor(0.0).float().cuda()
        
        # ---------------------------------------------------
        # ------ Color aggragation network prediction -------
        # ---------------------------------------------------
        aggregate_image_loss = torch.tensor(0.0).float().cuda()
        fusion_out_dict = None
        if opt.use_color_aggregation and iteration > opt.start_color_aggregation_iter:
            # Prediction
            fusion_out_dict = fuse_color(render_pkg, color_aggregation_network=color_aggregation_network, 
                                        iter_count=color_aggregate_iter_count, burn_start=color_aggregate_burn_start, burn_end=color_aggregate_burn_end, 
                                        iteration=iteration ,opts=opt)
            if fusion_out_dict is not None: 
                image_pred = fusion_out_dict["image_pred"]
                aggregate_ssim_loss = (1.0 - ssim(image_pred, gt_image))
                aggregate_l1 = l1_loss(image_pred, gt_image)
                aggregate_image_loss = (1.0 - opt.lambda_dssim) * aggregate_l1 + opt.lambda_dssim * aggregate_ssim_loss
        # ---------------------------------------------------
        # ------ End aggregation network prediction ---------
        # ---------------------------------------------------
        
        loss = normal_loss + photometric_loss
        if fusion_out_dict is None:
            loss += image_loss
        else:
            loss += (image_loss + aggregate_image_loss)/2
        if torch.isnan(loss): assert False, "Loss is NaN"
        
        loss.backward()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * image_loss.item() + 0.6 * ema_loss_for_log
            ema_single_view_for_log = 0.4 * normal_loss.item() + 0.6 * ema_single_view_for_log
            ema_multi_view_pho_for_log = 0.4 * photometric_loss.item() + 0.6 * ema_multi_view_pho_for_log
            if iteration % 10 == 0:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "Single": f"{ema_single_view_for_log:.{5}f}",
                    "Pho": f"{ema_multi_view_pho_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}"
                }
                progress_bar.set_postfix(loss_dict)
                progress_bar.update(10)
                if tb_writer:
                    tb_writer.add_scalar("L0/image_loss", image_loss.item(), iteration)
                    tb_writer.add_scalar("L0/total_loss", loss.item(), iteration)
                    tb_writer.add_scalar("L0/n_points", gaussians.get_xyz.shape[0], iteration)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            save_and_test(run_args, iteration, clock, scene, lambda n: save_l0(args.model_path, n, scene, color_aggregation_optimizer),
                          lambda view: render_l0(view, gaussians, scene, fuse=iteration >= opt.start_color_aggregation_iter)[0], tb_writer)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                mask = visibility_filter
                gaussians.max_radii2D[mask] = torch.max(gaussians.max_radii2D[mask], radii[mask])
                viewspace_point_tensor_abs = render_pkg["viewspace_points_abs"]
                gaussians.add_densification_stats(viewspace_point_tensor, viewspace_point_tensor_abs, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.densify_abs_grad_threshold, 
                                                opt.opacity_cull_threshold, scene.cameras_extent, size_threshold)
            
            # reset_opacity
            if iteration < opt.densify_until_iter:
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

                if (opt.opacity_decay > 0 and opt.opacity_decay < 1 and iteration % opt.opacity_decay_interval == 0 and iteration > opt.densify_from_iter):
                    gaussians.decay_opacity(opt.opacity_decay)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                app_model.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)
                app_model.optimizer.zero_grad(set_to_none = True)
                # Color aggregation backward
                if opt.use_color_aggregation and iteration > opt.start_color_aggregation_iter:
                    color_aggregation_optimizer.step()
                    color_aggregation_optimizer.zero_grad()
                    color_aggregate_iter_count += 1

    return gaussians, scene, clock.elapsed()

def jpg_warp_sources(scene, model_path):
    """The original's render.py warps from JPEG copies of the training images; in --mode painters
    the training does so too. The ground truth stays as it is."""
    jpg_dir = os.path.join(model_path, "train_jpg_cache", "images")
    os.makedirs(jpg_dir, exist_ok=True)
    train_cams = scene.getTrainCameras()
    originals = [scene.original_image_list[idx].clone() for idx in range(len(train_cams))]
    for idx, cam in enumerate(train_cams):
        jpg_path = os.path.join(jpg_dir, f"{cam.image_name}.jpg")
        torchvision.utils.save_image(originals[idx], jpg_path)
        image = np.array(Image.open(jpg_path))
        if np.max(image) > 1.0:
            image = image / 255.0
        scene.original_image_list[idx] = torch.from_numpy(image).float().permute(2, 0, 1).cuda()
        cam.original_image = originals[idx]
    logging.info(f"[IBGS] warp sources of {len(train_cams)} training views are JPEG copies in {jpg_dir}")

def render_l0(view, gaussians, scene, no_grad=True, do_find_closest_frame=True,
              do_render_src_depth=False, return_depth_normal=True, fuse=True):
    with torch.no_grad() if no_grad else contextlib.nullcontext():
        background = torch.tensor([0.0, 0.0, 0.0], device="cuda")
        render_pkg = render(view, gaussians, scene, scene.pipe, scene.sub_args, background,
                            learnt_normal=scene.learnt_normal, nb_src_frames=scene.nb_src_frames,
                            buffer_length=scene.buffer_length, depth_error_threshold=scene.depth_error_threshold,
                            app_model=scene.app_model, do_find_closest_frame=do_find_closest_frame,
                            do_render_src_depth=do_render_src_depth, return_depth_normal=return_depth_normal)
        image = render_pkg["app_image"] if render_pkg["app_image"] is not None else render_pkg["render"]
        if fuse and scene.opt.use_color_aggregation and scene.color_net is not None:
            with autocast() if scene.opt.enable_mix_precision else contextlib.nullcontext():
                fusion_out_dict = fuse_color(render_pkg, color_aggregation_network=scene.color_net,
                                             iter_count=None, burn_start=None, burn_end=None,
                                             iteration=10**9, opts=scene.opt)
            if fusion_out_dict is not None:
                image = fusion_out_dict["image_pred"]
        return image.clamp(0, 1), render_pkg

def save_l0(model_path, iteration, scene, color_net_opt=None):
    scene.save(iteration)
    scene.app_model.save_weights(model_path, iteration)
    if scene.color_net is not None:
        color_net_dir = f"{model_path}/color_aggregate_checkpoint/{iteration}"
        os.makedirs(color_net_dir, exist_ok=True)
        torch.save(scene.color_net.state_dict(), f"{color_net_dir}/color_aggregation_network.pth")
        if color_net_opt is not None:
            torch.save(color_net_opt.state_dict(), f"{color_net_dir}/color_aggregation_optimizer.pth")

def l0_params(args, iterations):
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    argv = l0_argv(args, iterations)
    for k in ("multi_view_max_angle", "multi_view_max_dis"):
        if getattr(args, k, None) is not None:
            argv += [f"--{k}", str(getattr(args, k))]
    for k in ("exposure_compensation", "enable_exposure_correction"):
        if getattr(args, k, False):
            argv.append(f"--{k}")
    l0_args = set_l0_options(parser.parse_args(argv), args)
    pipe = pp.extract(l0_args)
    pipe.accelerate = use_our_kernel(args.mode)
    return lp.extract(l0_args), op.extract(l0_args), pipe, l0_args

def training_vanilla(args, dataset, opt, pipe, logger, tb_writer):
    _, scene, train_time = training(*l0_params(args, args.iterations), args, tb_writer)
    logger.info("\n[ITER {}] Saving Gaussians".format(args.iterations))
    save_l0(args.model_path, args.iterations, scene, scene.color_net_opt)
    return {"l0_sec": train_time}

class JointParams(ParamGroup):
    def __init__(self, parser):
        self.l0_xyz_lr_scale = -1.0
        self.l0_feature_lr_scale = -1.0
        self.l0_opacity_lr_scale = -1.0
        self.l0_scaling_lr_scale = -1.0
        self.l0_rotation_lr_scale = -1.0
        self.l0_normal_lr_scale = -1.0
        self.l0_offset_lr_scale = -1.0
        self.l0_app_lr_scale = -1.0
        self.l0_color_lr_scale = -1.0
        super().__init__(parser, "IBGS Joint Parameters")

class Layer0(L0):
    tag = "IBGS"
    clamp_seed_image = False
    lr_names = L0.lr_names + ("nor", "off", "app", "color")

    def train(self, iterations, tb_writer):
        return training(*l0_params(self.args, iterations), self.args, tb_writer)

    def scale_lr(self):
        gaussians, scene, opt = self.gaussians, self.scene, self.scene.opt
        s_xyz, s_feat, s_op, s_scl, s_rot, s_nor, s_off, s_app, s_col = scales = tuple(
            l0_scale(self.dataset, f"l0_{name}_lr_scale") for name in (
                "xyz", "feature", "opacity", "scaling", "rotation", "normal", "offset", "app", "color"))
        scale_map = {"xyz": s_xyz, "f_dc": s_feat, "f_rest": s_feat, "opacity": s_op, "scaling": s_scl,
                     "rotation": s_rot, "normal": s_nor, "offset": s_off}
        for param_group in gaussians.optimizer.param_groups:
            param_group["lr"] = param_group["lr"] * scale_map[param_group["name"]]
        spatial_lr_scale = gaussians.spatial_lr_scale
        gaussians.xyz_scheduler_args = get_expon_lr_func(
            lr_init=opt.position_lr_init * spatial_lr_scale * s_xyz, lr_final=opt.position_lr_final * spatial_lr_scale * s_xyz,
            lr_delay_mult=opt.position_lr_delay_mult, max_steps=opt.position_lr_max_steps)
        gaussians.offset_scheduler_args = get_expon_lr_func(
            lr_init=opt.position_lr_init * spatial_lr_scale * 0.5 * s_off, lr_final=opt.position_lr_final * spatial_lr_scale * 0.5 * s_off,
            lr_delay_mult=opt.position_lr_delay_mult, max_steps=opt.position_lr_max_steps)
        for optimizer, scale in ((scene.app_model.optimizer, s_app), (scene.color_net_opt, s_col)):
            if optimizer is not None:
                for param_group in optimizer.param_groups:
                    param_group["lr"] = param_group["lr"] * scale
        return scales

    def start(self, joint_iters):
        self.color_aggregate_iter_count = 1 + max(0, self.l0_iters - 1 - self.scene.opt.start_color_aggregation_iter)

    def update_lr(self, iteration):
        opt, iteration = self.scene.opt, self.l0_iters + iteration
        self.gaussians.update_learning_rate_offset(iteration)
        if opt.use_color_aggregation and iteration in opt.color_aggregation_reduce_lr_iter:
            self.scene.color_net_opt.param_groups[0]["lr"] *= 0.5

    def _render(self, view, background, **kw):
        scene = self.scene
        return render(view, self.gaussians, scene, scene.pipe, scene.sub_args, background,
                      learnt_normal=scene.learnt_normal, nb_src_frames=scene.nb_src_frames,
                      buffer_length=scene.buffer_length, depth_error_threshold=scene.depth_error_threshold,
                      app_model=scene.app_model, **kw)

    def render(self, view, background, override_color=None):
        if override_color is None:
            return render_l0(view, self.gaussians, self.scene)[0].float()
        return self._render(view, background, do_find_closest_frame=True, override_color=override_color)["render"]

    def joint_render(self, view, background):
        opt = self.scene.opt
        self.viewpoint_cam = view
        self.render_pkg = render_pkg = self._render(view, background, render_geo=True, return_depth_normal=True)
        image = render_pkg["app_image"] if render_pkg["app_image"] is not None else render_pkg["render"]
        if opt.use_color_aggregation:
            fusion_out_dict = fuse_color(render_pkg, color_aggregation_network=self.scene.color_net,
                                         iter_count=self.color_aggregate_iter_count, burn_start=1,
                                         burn_end=1 + opt.color_aggregate_burnin_steps,
                                         iteration=10**9, opts=opt)
            if fusion_out_dict is not None:
                image = fusion_out_dict["image_pred"]
        return image

    def extra_loss(self, loss, gt_image, iteration):
        l0_opt, render_pkg, viewpoint_cam = self.scene.opt, self.render_pkg, self.viewpoint_cam
        iteration = self.l0_iters + iteration

        # single-view loss
        normal_loss = torch.tensor(0.0).float().cuda()
        if iteration > l0_opt.single_view_weight_from_iter:
            weight = l0_opt.single_view_weight
            normal = render_pkg["rendered_normal"]
            depth_normal = render_pkg["median_intersected_depth_normal"]
            normal_loss1 = 0.4 * weight * (((depth_normal - normal)).abs().sum(0)).mean()
            normal_loss2 = 0.6 * weight * (1- ((depth_normal * normal).sum(0))).mean()
            normal_loss = (normal_loss1 + normal_loss2)

        # multi-view loss
        photometric_loss = torch.tensor(0.0).float().cuda()
        if iteration > l0_opt.multi_view_weight_from_iter:
            warped_image = render_pkg['warped_image'].view(-1,3,viewpoint_cam.image_height,viewpoint_cam.image_width)
            warped_image = warped_image[:l0_opt.nb_visible_src_frames]
            cam_feat = render_pkg['cam_feat'].view(-1,4,viewpoint_cam.image_height,viewpoint_cam.image_width)[:l0_opt.nb_visible_src_frames]

            valid_mask = torch.sum(cam_feat, dim=1, keepdim=True) > 0 # nb_visible_src_frames 1 H W
            ref_image = gt_image.unsqueeze(0) # 1 3 H W

            masked_warped_image = valid_mask.float()*warped_image + (1-valid_mask.float())*ref_image

            if torch.sum(valid_mask)>0:
                photometric_ssim_loss = 1 - torch.stack([compute_photometric_ssim(ref_image[0], masked_warped_image[i], size_average=False).mean(0) for i in range(len(masked_warped_image))])
                photometric_ssim_loss = torch.sum(photometric_ssim_loss*valid_mask[:,0]) / torch.sum(valid_mask[:,0])
                photometric_l1_loss =  torch.abs(ref_image-masked_warped_image).mean(1)
                photometric_l1_loss = torch.sum(photometric_l1_loss*valid_mask[:,0]) / torch.sum(valid_mask[:,0])
                photometric_loss = ((1-l0_opt.photo_ssim_weight)*photometric_l1_loss + l0_opt.photo_ssim_weight*photometric_ssim_loss)
                photometric_loss = photometric_loss * l0_opt.photo_weight
                photometric_loss = photometric_loss.mean()

        loss = loss + normal_loss + photometric_loss
        if torch.isnan(loss): assert False, "Loss is NaN"
        return loss

    def step(self):
        scene = self.scene
        self.gaussians.optimizer.step()
        scene.app_model.optimizer.step()
        self.gaussians.optimizer.zero_grad(set_to_none = True)
        scene.app_model.optimizer.zero_grad(set_to_none = True)
        if scene.opt.use_color_aggregation:
            scene.color_net_opt.step()
            scene.color_net_opt.zero_grad()
            self.color_aggregate_iter_count += 1

    def save(self, iteration):
        save_l0(self.args.model_path, iteration, self.scene)

def training_painters(args, dataset, opt, pipe, logger, tb_writer):
    return run_residual(Layer0(args, dataset, pipe, logger), opt, tb_writer)

def post_parse(args):
    """The original's options per scene (its exp_script.py), kept in cfg_args for render.py."""
    scene = os.path.basename(os.path.normpath(args.source_path)).lower()
    if scene in ("drjohnson", "playroom"):
        typed = getattr(args, "l0_options", {})
        args.multi_view_max_angle = typed.get("multi_view_max_angle", 50)
        args.multi_view_max_dis = typed.get("multi_view_max_dis", 4.5)
    elif scene in ("truck", "train"):
        args.exposure_compensation = True
        args.enable_exposure_correction = True

def main():
    painter_main(
        "IBGS", joint_params_cls=JointParams, safe_state=safe_state, post_parse=post_parse,
        training_vanilla=training_vanilla, training_painters=training_painters)
