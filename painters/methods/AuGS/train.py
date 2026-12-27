"""AuGS trains in three stages (the original's train_mcmc.py, train_2d.py and refine.py, called in stages.py),
with the options of its benchmark.py. In --mode painters Layer 1 trains in the third one."""
import os
import torch
from bases.AuGS.scene import scene_points
from bases.AuGS.scene.dataset_readers import sceneLoadTypeCallbacks
from painters.methods.AuGS.model import GaussianModel, Scene, render
from bases.AuGS.utils.general_utils import safe_state
from argparse import ArgumentParser
from bases.AuGS.arguments import ModelParams, PipelineParams, OptimizationParams

from painters.args import cli_has, l0_model_argv, set_l0_options
from painters.kernels import use_our_kernel
from painters.residual.joint import L0, set_on_iteration, train_joint
from painters.residual.l1_init import make_layer1
from painters.run_io import save_and_test
from painters.schedule import make_layer1_opt
from painters.train import painter_main

RATIO = 0.1
UPSTREAM_OPACITY_REG = {"drjohnson": 0.001}
REFINE_ARGV = ["--position_lr_init", "0.000016", "--position_lr_final", "0.000016",
               "--feature_lr", "0.001", "--opacity_lr", "0.02",
               "--scaling_lr", "0.002", "--rotation_lr", "0.0005",
               "--opadir_lr", "0.001", "--theta_lr", "0.0002", "--beta_lr", "0.002"]
# What stage 3 takes from the command line; the other L0 options are stage 1's.
REFINE_OPTIONS = ("opadir_lr", "theta_lr", "beta_lr", "lambda_dssim", "random_background")
# Iterations per training view: of stage 3, and of the growth of Layer 1 in it.
REFINE_MULT = 30
DENSIFY_MULT = 20
SEED = [0]   # --augs_seed, for the safe_state that painter_main calls

def l0_argv(args, work_path):
    argv = ["-s", os.path.abspath(args.source_path), "-m", work_path, "--sh_degree", str(args.sh_degree)]
    if args.resolution != -1:
        argv += ["-r", str(args.resolution)]
    if args.eval:
        argv.append("--eval")
    return argv + l0_model_argv(args, skip=("sh_degree",))

def l0_recipe(args, logger=None):
    """-> (--cap_max, iterations of stage 1, last iteration of stage 3, number of training views)"""
    if os.path.exists(os.path.join(args.source_path, "sparse")):
        scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.depths, args.eval)
    elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
        scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, False, args.depths, args.eval)
    else:
        raise ValueError(f"Unknown scene type at {args.source_path}")
    n_points, n_cam = scene_info.point_cloud.points.shape[0], len(scene_info.train_cameras)
    scene_name = os.path.basename(os.path.normpath(args.source_path))
    cap_max = getattr(args, "l0_options", {}).get("cap_max", int(scene_points.get(scene_name, n_points) / (RATIO + 1.0)))
    base_iter = args.iterations
    refine_iter = base_iter + n_cam * REFINE_MULT
    if logger:
        logger.info(f"[AuGS L0] init_pts={n_points} n_cam={n_cam} cap_max={cap_max} "
                    f"base_iter={base_iter} refine_iter={refine_iter}")
    return cap_max, base_iter, refine_iter, n_cam

def stage1_mcmc(args, work_path, cap_max, iterations, logger):
    from painters.methods.AuGS import stages
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    argv = l0_argv(args, work_path) + [
        "--iterations", str(iterations), "--cap_max", str(cap_max),
        "--opacity_lr", "0.05", "--densify_until_iter", "25000"]
    scene_name = os.path.basename(os.path.normpath(args.source_path))
    if scene_name in UPSTREAM_OPACITY_REG and not args.no_augs_upstream_oreg:
        argv += ["--opacity_reg", str(UPSTREAM_OPACITY_REG[scene_name])]
    l0_args = set_l0_options(parser.parse_args(argv), args)
    logger.info(f"[AuGS L0/1-mcmc] {iterations} iters cap_max={cap_max} -> {work_path}")
    pipe = pp.extract(l0_args)
    pipe.accelerate = use_our_kernel(args.mode)
    return stages.train_mcmc(l0_args, lp.extract(l0_args), op.extract(l0_args), pipe,
                             testing_iterations=[-1], saving_iterations=[iterations],
                             checkpoint_iterations=[], checkpoint=None, debug_from=-1)

def stage2_augment(args, work_path, base_iter, logger):
    from painters.methods.AuGS import stages
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    l0_args = parser.parse_args(l0_argv(args, work_path))
    l0_args.iterations = base_iter
    l0_args.xy_2d_lr = 0.001
    l0_args.color_2d_lr = 0.01
    l0_args.opacity_2d_lr = 0.02
    l0_args.scale_2d_lr = 0.001
    l0_args.rotation_2d_lr = 0.02
    l0_args.ratio = RATIO
    l0_args.workers = 4
    l0_args.quiet = True
    l0_args.seed = args.augs_seed
    logger.info(f"[AuGS L0/2-augment] 2D kernels + WPCA projection (ratio={RATIO})")
    dataset = lp.extract(l0_args)
    dataset.accelerate = use_our_kernel(args.mode)
    return stages.train_2d(l0_args, dataset)

def stages_1_2(args, logger):
    """-> (folder, point cloud for stage 3, last iteration of stage 3, number of training views, seconds)"""
    work_path = os.path.join(args.model_path, "_augs_l0")
    os.makedirs(work_path, exist_ok=True)
    cap_max, base_iter, refine_iter, n_cam = l0_recipe(args, logger)
    mcmc_time = stage1_mcmc(args, work_path, cap_max, base_iter, logger)
    augment_time = stage2_augment(args, work_path, base_iter, logger)
    logger.info(f"[AuGS L0] loop-only time: mcmc={mcmc_time:.1f}s augment={augment_time:.1f}s")
    aug_ply = os.path.join(work_path, "point_cloud", f"iteration_{base_iter}", "aug_point_cloud_init.ply")
    return work_path, aug_ply, refine_iter, n_cam, mcmc_time + augment_time

def refine_params(args, work_path, refine_iter):
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    l0_args = parser.parse_args(l0_argv(args, work_path) + ["--iterations", str(refine_iter)] + REFINE_ARGV)
    set_l0_options(l0_args, args, REFINE_OPTIONS)
    pipe = pp.extract(l0_args)
    pipe.accelerate = use_our_kernel(args.mode)
    return lp.extract(l0_args), op.extract(l0_args), pipe

def stage3_refine(args, work_path, aug_ply, refine_iter, logger, tb_writer):
    from painters.methods.AuGS import stages
    dataset, opt, pipe = refine_params(args, work_path, refine_iter)
    logger.info(f"[AuGS L0/3-refine] {refine_iter} iters from {aug_ply}")
    background = torch.zeros(3, device="cuda")

    def on_save(iteration, clock, scene):
        save_and_test(args, iteration, clock, scene, lambda n: save_l0(args.model_path, n, scene.gaussians),
                      lambda view: render(view, scene.gaussians, background, pipe=pipe)["render"], tb_writer)

    return stages.refine(dataset, opt, pipe, on_save=on_save, testing_iterations=[-1],
                         saving_iterations=[refine_iter, *args.save_iterations, *args.test_iterations],
                         checkpoint=aug_ply, debug_from=-1)

def training(args, logger, tb_writer):
    work_path, aug_ply, refine_iter, _, train_time = stages_1_2(args, logger)
    refine_time = stage3_refine(args, work_path, aug_ply, refine_iter, logger, tb_writer)
    logger.info(f"[AuGS L0] loop-only time: refine={refine_time:.1f}s")

    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    dataset = lp.extract(parser.parse_args(l0_argv(args, work_path)))
    safe_state(False)
    gaussians = GaussianModel(args.sh_degree)
    scene = Scene(dataset, gaussians, shuffle=False)
    gaussians.load_ply(os.path.join(work_path, "point_cloud", f"iteration_{refine_iter}", "point_cloud.ply"))
    return gaussians, scene, train_time + refine_time

def save_l0(model_path, iteration, gaussians):
    layer_dir = os.path.join(model_path, "point_cloud", f"iteration_{iteration}", "layer_0")
    os.makedirs(layer_dir, exist_ok=True)
    gaussians.save_ply(os.path.join(layer_dir, "point_cloud.ply"))

def training_vanilla(args, dataset, opt, pipe, logger, tb_writer):
    gaussians, _, train_time = training(args, logger, tb_writer)
    save_l0(args.model_path, args.iterations, gaussians)
    return {"l0_sec": train_time}

class Layer0(L0):
    tag = "AuGS"

    def render(self, view, background, override_color=None):
        return render(view, self.gaussians, background, override_color=override_color, pipe=self.pipe)["render"]

    def joint_render(self, view, background):
        render_pkg = render(view, self.gaussians, background, pipe=self.pipe)
        self.radii, self.is_used = render_pkg["radii"], render_pkg["is_used"]
        return render_pkg["render"]

    def step(self):
        self.gaussians.optimizer.step(self.additional_kernel_mask, self.radii.shape[0])
        self.vd_optimizer.step()
        self.opacity_optimizer.step((~self.additional_kernel_mask) & self.is_used, self.radii.shape[0])
        self.gaussians.optimizer.zero_grad(set_to_none = True)
        self.vd_optimizer.zero_grad(set_to_none = True)

    def save(self, iteration):
        save_l0(self.args.model_path, iteration, self.gaussians)

def stage3_joint(args, dataset, opt, pipe, work_path, aug_ply, refine_iter, n_cam, logger, tb_writer):
    """The original's refine.training() with Layer 1; `opt` and `pipe` are Layer 1's."""
    from painters_kernels.AuGS2D import SparseGaussianAdam
    l0_dataset, l0_opt, _ = refine_params(args, work_path, refine_iter)
    l0_opt.optimizer_type = "sparse_adam"
    safe_state(False, args.augs_seed)
    gaussians = GaussianModel(args.sh_degree, l0_opt.optimizer_type)
    scene = Scene(l0_dataset, gaussians)

    # Load checkpoint
    first_iter = gaussians.load_ply(aug_ply)

    additional_kernel_count = gaussians.get_theta.shape[0]
    additional_kernel_mask = torch.full((gaussians.get_xyz.shape[0], ), False, dtype=torch.bool, device="cuda")
    additional_kernel_mask[-additional_kernel_count:] = True

    gaussians._theta.data[:] = torch.clip(gaussians._theta.data * 7 / torch.pi, min=0.01, max=1.0)

    # Optimizers
    gaussians.training_setup(l0_opt)
    opacity_optimizer = SparseGaussianAdam(
        [{'params': [gaussians._opacity], 'lr': l0_opt.opacity_lr, 'name': 'opacity'}],
        lr = 0.0, eps=1e-15
    )
    vd_optimizer = torch.optim.Adam([
        {'params': [gaussians._opa_dir], 'lr': l0_opt.opadir_lr, "name": "opa_dir"},
        {'params': [gaussians._theta], 'lr': l0_opt.theta_lr, "name": "theta"},
        {'params': [gaussians._beta], 'lr': l0_opt.beta_lr, "name": "beta"}
    ], lr=0.0, eps=1e-15)

    background = torch.zeros(3, device="cuda")

    joint_iters = refine_iter - int(first_iter) + 1
    logger.info(f"[AuGS L0/3-refine JOINT] {joint_iters} iters ({first_iter}->{refine_iter}) from {aug_ply}")
    update_until = int(dataset.l1_update_until) if cli_has("--l1_update_until") else n_cam * DENSIFY_MULT
    logger.info(f"[AuGS-SCHED] l1_update_until -> {update_until}")
    layer1_opt = make_layer1_opt(opt, max_steps=joint_iters, update_until=update_until)
    layer1_opt.iterations = joint_iters

    layer0 = Layer0(args, dataset, None, logger)   # no pipe: the seeding renders with the original kernel
    layer0.gaussians, layer0.scene, layer0.l0_iters = gaussians, scene, int(first_iter) - 1
    layer0.vd_optimizer, layer0.opacity_optimizer = vd_optimizer, opacity_optimizer
    layer0.additional_kernel_mask = additional_kernel_mask
    layer1 = make_layer1(layer0, layer1_opt, background)
    layer0.pipe = pipe
    gaussians.optimizer.zero_grad(set_to_none = True)
    vd_optimizer.zero_grad(set_to_none = True)
    torch.cuda.empty_cache()

    save = set_on_iteration(layer0, layer1, layer1_opt, background, tb_writer)

    l0_lr_scale = dataset.l0_lr_scale
    logger.info(f"[AuGS Joint] L0 LR scale = {l0_lr_scale}")
    if l0_lr_scale != 1.0:
        for optimizer in (gaussians.optimizer, opacity_optimizer, vd_optimizer):
            for param_group in optimizer.param_groups:
                param_group["lr"] = param_group["lr"] * l0_lr_scale
        xyz_scheduler_args = gaussians.xyz_scheduler_args
        gaussians.xyz_scheduler_args = lambda iteration: xyz_scheduler_args(iteration) * l0_lr_scale

    train_time = train_joint(layer0, layer1, layer1_opt, background, joint_iters, tb_writer)
    scene.save(refine_iter)
    save(args.iterations)
    return train_time

def training_painters(args, dataset, opt, pipe, logger, tb_writer):
    work_path, aug_ply, refine_iter, n_cam, l0_time = stages_1_2(args, logger)
    joint_time = stage3_joint(args, dataset, opt, pipe, work_path, aug_ply, refine_iter, n_cam, logger, tb_writer)
    return {"l0_sec": l0_time, "joint_sec": joint_time}

def extra_args(parser):
    parser.add_argument("--base_config", type=str, default=None)
    parser.add_argument("--augs_seed", type=int, default=0)
    parser.add_argument("--no_augs_upstream_oreg", action="store_true")

def post_parse(args):
    if not hasattr(args, "depths"):
        args.depths = ""
    SEED[0] = args.augs_seed
    if args.mode == "painters" and cli_has("--l1_update_until") and args.l1_prune_ratio > 0.0:
        limit = l0_recipe(args)[3] * REFINE_MULT   # the joint window minus 1: prune_iter would raise after stage 2
        if args.l1_update_until > limit:
            raise SystemExit(f"[train] --l1_update_until {args.l1_update_until} must be at most {limit} "
                             f"({REFINE_MULT} x the training views) with the L1 prune on, or turn it off (--l1_prune_ratio 0).")
    if args.save_iterations or args.test_iterations:
        _, base_iter, refine_iter, _ = l0_recipe(args)
        return base_iter + 1, refine_iter

def main():
    painter_main(
        "AuGS", safe_state=lambda quiet: safe_state(quiet, SEED[0]), extra_args=extra_args, post_parse=post_parse,
        resolve_schedule=False,
        training_vanilla=training_vanilla, training_painters=training_painters)
