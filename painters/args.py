import argparse
import importlib
import json
import os
import sys

from painters.kernels import use_our_kernel
from painters.schedule import l1_growth_end, resolve_phase_iters


def cli_has(flag, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    return any(a == flag or a.startswith(flag + "=") for a in argv)


LAYER_KERNEL_BYTES = 48 * 1024   # the most shared memory that a block of the eval render can have


# sized as in the kernel's launcher: the three MLPs of a layer
def layer_kernel_bytes(feat_dim, n_offsets, hidden):
    return 4 * (3 * (feat_dim + 3) * hidden + 3 * hidden + 11 * n_offsets * (hidden + 1))


def add_painter_args(parser):
    parser.add_argument("--gpu", type=str, default="-1")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])


# act on both layers, or on the run
_SHARED = set("""source_path model_path images resolution white_background data_device eval sh_degree
    iterations lambda_dssim base mode base_config augs_seed no_augs_upstream_oreg gpu quiet
    detect_anomaly save_iterations test_iterations""".split())
# an anchor layer: Layer 1, and the L0 of ScaffoldGS
_L1 = set("""feat_dim n_offsets voxel_size update_depth update_init_factor update_hierachy_factor ratio
    appearance_dim use_feat_bank add_opacity_dist add_cov_dist add_color_dist lambda_scaling_reg
    joint_start_iter sigmoid_scale""".split())
_NO_KERNEL = ("use_feat_bank", "add_opacity_dist", "add_cov_dist", "add_color_dist")
# options of the originals that do nothing in our loops (most of them in the originals too)
_NO_MCMC = "percent_dense opacity_reset_interval densify_grad_threshold "
_UNUSED = {
    "": """convert_SHs_python compute_cov3D_python debug antialiasing position_lr_delay_mult depths
        depth_l1_weight_init depth_l1_weight_final train_test_exp exposure_lr_init exposure_lr_final
        exposure_lr_delay_steps exposure_lr_delay_mult optimizer_type port disable_viewer ip
        checkpoint_iterations start_checkpoint""",
    "AuGS": _NO_MCMC, "MCMC3DGS": _NO_MCMC,
    "StudentSplattingScooping": _NO_MCMC + "position_lr_init position_lr_final",
    "IBGS": "scale_loss_weight shuffle_source_frame",
    "MipSplatting": "ray_jitter resample_gt_image load_allres sample_more_highres",
    "ResGS": "percent_dense",
    "ScaffoldGS": """percent_dense lowpoly ds undistorted offset_lr_delay_mult mlp_opacity_lr_delay_mult
        mlp_cov_lr_delay_mult mlp_color_lr_delay_mult mlp_featurebank_lr_init mlp_featurebank_lr_final
        mlp_featurebank_lr_delay_mult mlp_featurebank_lr_max_steps appearance_lr_init appearance_lr_final
        appearance_lr_delay_mult appearance_lr_max_steps""",
}
# the joint phase has its own option for these; the original's sets it too
_JOINT = {
    "ResGS": {"opacity_reduce_interval": "l0_op_reduce_interval", "prune_until": "l0_op_prune_until",
              "min_opacity": "l0_op_min_opacity"},
    "StudentSplattingScooping": {"densification_interval": "l0_recycle_interval",
                                 "densify_until_iter": "l0_recycle_until"},
}


def _upstream_defaults(base):
    module, out = importlib.import_module(f"bases.{base}.arguments"), {}
    for group in ("ModelParams", "OptimizationParams", "PipelineParams"):
        if hasattr(module, group):
            out.update(vars(getattr(module, group)(argparse.ArgumentParser())))
    out = {k.lstrip("_"): v for k, v in out.items()}
    return {k: v for k, v in out.items() if k not in _SHARED}


# The original's options go to the L0 (args.l0_options, only what was typed);
# an option that would do nothing in this base and mode stops the run.
def parse_options(parser, base, argv, config_dir=None):
    upstream = _upstream_defaults(base)
    unused = set((_UNUSED[""] + " " + _UNUSED.get(base, "")).split())
    if base == "ScaffoldGS":
        unused.discard("debug")
        upstream.update(debug_from=-1, lambda_scaling_reg=0.01)
    l0 = {k: v for k, v in upstream.items() if k not in unused}
    l1 = _L1 | {a.dest for a in parser._actions if a.dest.startswith(("l0_", "l1_", "layer1_"))}
    if base == "AuGS":
        l1.discard("joint_start_iter")   # its joint phase is its third stage

    group = parser.add_argument_group(f"Layer 0 options of upstream {base}")
    known = {a.dest for a in parser._actions}
    for k, v in l0.items():
        if k not in known:
            kind = (dict(action="store_true") if isinstance(v, bool) else
                    dict(nargs="+", type=type(v[0])) if isinstance(v, list) else dict(type=type(v)))
            group.add_argument("--" + k, default=argparse.SUPPRESS, **kind)
    for k in sorted(unused - known):
        parser.add_argument("--" + k, nargs="*", default=argparse.SUPPRESS)
    for a in parser._actions:
        if a.dest in _NO_KERNEL or a.dest in ("appearance_dim", "white_background"):
            a.help = argparse.SUPPRESS
        elif a.dest not in _SHARED | set(l0) | l1 | {"help"}:
            a.help = argparse.SUPPRESS

    args = parser.parse_args(argv)
    flags = _benchmark_flags(base, args.source_path, argv)
    argv = _config_options(parser, args, config_dir) + argv
    unset = object()
    typed = vars(parser.parse_args(argv, argparse.Namespace(**{a.dest: unset for a in parser._actions})))
    typed = {k: v for k, v in typed.items() if v is not unset}
    sys.argv[1:] = flags + argv   # the last value counts; cli_has reads it
    args = parser.parse_args()
    for k in typed:
        if k in _SHARED or k in l0 or (k in l1 and args.mode != "vanilla"):
            continue
        why = f"is not supported with --base {base}"
        twin = "l1_update_until" if k == "update_until" else "layer1_" + k
        if k in l1:
            why = "sets Layer 1 or the joint phase, which --mode vanilla does not train"
        elif twin in l1 and args.mode != "vanilla":
            why += f"; for Layer 1 use --{twin}"
        raise SystemExit(f"[train] --{k} {why}.")

    for k, joint in _JOINT.get(base, {}).items():
        if k in typed and joint not in typed:
            setattr(args, joint, typed[k])
    # the per-scene knobs (default None) reach the L0 as arguments of their own
    options = {k: v for k, v in typed.items()
               if (k in l0 and parser.get_default(k) is not None) or k == "lambda_dssim"}
    if len(options.get("change_iter", [0, 0])) != len(options.get("resolution_scales", [0, 0, 0])) - 1:
        raise SystemExit("[train] --change_iter needs one iteration less than --resolution_scales has levels.")
    if options and base != "ScaffoldGS":   # there the parsed values are the L0's
        args.l0_options = options
    return args


def _benchmark_flags(base, source_path, argv):
    from full_eval import dataset_of, settings_for, train_flags, warn_resized
    scene = os.path.basename(os.path.normpath(source_path))
    if dataset_of(scene)[1] is None:
        return []
    flags = [str(v) for v in train_flags(base, scene)]
    print("[train] %s: benchmark defaults %s (an explicit flag wins)" % (scene, " ".join(flags)), flush=True)
    warn_resized([settings_for(base, scene)[1]["resolution"]], argv)
    return flags


# the options of --base_config, or of the scene's file in config_dir
def _config_options(parser, args, config_dir):
    from full_eval import dataset_of
    path = getattr(args, "base_config", None)
    if not path and config_dir and args.source_path:
        path = os.path.join(config_dir, os.path.basename(os.path.normpath(args.source_path)) + ".json")
    if not path or not os.path.isfile(path):
        return []   # check_paths refuses a given one that is missing
    with open(path) as f:
        config = json.load(f)
    folder, name = os.path.split(os.path.realpath(path))
    if config_dir and folder == os.path.realpath(config_dir) and dataset_of(os.path.splitext(name)[0])[1]:
        config.pop("resolution", None)   # full_eval.py picks the images of a benchmark scene
    known, options = parser._option_string_actions, ["--base_config", path]
    for k, v in config.items():
        # train.py has read the named ones before the file
        if "--" + k not in known or k in ("help", "base", "mode", "gpu", "base_config"):
            raise SystemExit(f"[train] --base_config {path}: unknown key {k!r}.")
        if isinstance(v, bool) and known["--" + k].nargs in (0, "*"):
            options += ["--" + k] if v else ["--no_" + k] if "--no_" + k in known else []
        else:
            options += ["--" + k, *map(str, v if isinstance(v, list) else [v])]
    return options


def set_l0_options(sub_args, args, only=None):
    for k, v in getattr(args, "l0_options", {}).items():
        if only is None or k in only:
            setattr(sub_args, k, v)
    return sub_args


def check_paths(args, base):
    if not args.source_path or not args.model_path:
        raise SystemExit("[train] the following arguments are required: -s/--source_path, -m/--model_path")
    if not os.path.isdir(args.source_path):
        raise SystemExit(f"[train] -s/--source_path: no such folder: {args.source_path!r}")
    scene_files = ["sparse", "transforms_train.json"]   # Colmap, Blender: what the original's Scene tests
    if base == "MipSplatting" and args.mode == "vanilla":
        scene_files.append("metadata.json")   # its multi-scale Blender scenes
    if not any(os.path.exists(os.path.join(args.source_path, f)) for f in scene_files):
        raise SystemExit(f"[train] -s/--source_path: {args.source_path!r} is not a Colmap or Blender scene "
                         f"(it has no {' or '.join(scene_files)})")
    base_config = getattr(args, "base_config", None)
    if base_config and not os.path.isfile(base_config):
        raise SystemExit(f"[train] --base_config: no such file: {base_config!r}")


# `iterations`: the first and last one that --save_iterations and --test_iterations can name
def check_supported(args, base, iterations):
    def bad(msg):
        raise SystemExit(f"[train] {msg}")

    if getattr(args, "white_background", False):
        config = getattr(args, "base_config", None)
        bad("--white_background is not supported: the background is black."
            + (f" If it comes from {config}, give a --base_config without it." if config else ""))
    for flag in ("save_iterations", "test_iterations"):
        for n in getattr(args, flag):
            if not iterations[0] <= n <= iterations[1]:
                bad(f"--{flag} {n}: must be in {iterations[0]}..{iterations[1]}"
                    + (" (AuGS: its last stage, which follows --iterations)." if base == "AuGS" else "."))
    if base == "ScaffoldGS" or args.mode != "vanilla":
        off = ["--appearance_dim > 0"] if args.appearance_dim > 0 else []
        off += [f"--{f}" for f in _NO_KERNEL if getattr(args, f)]
        if off:
            bad(f"{', '.join(off)}: the kernel that renders the trained model does not implement "
                f"{'it' if len(off) == 1 else 'them'}, so render.py would fail.")
        fits = {f: [k for k in range(1, 100) if layer_kernel_bytes(f, k, f) <= LAYER_KERNEL_BYTES]
                for f in (16, 32)}   # the hidden sizes of the kernels
        if args.n_offsets not in fits.get(args.feat_dim, []):
            bad(f"--feat_dim {args.feat_dim} --n_offsets {args.n_offsets}: render.py has no kernel for this size. "
                "Allowed: " + ", ".join(f"--feat_dim {f} with --n_offsets 1..{k[-1]}" for f, k in fits.items()) + ".")
    if args.mode == "painters":
        if base == "ScaffoldGS" and args.joint_start_iter <= 0:
            bad(f"--joint_start_iter {args.joint_start_iter}: the residual layer of ScaffoldGS starts "
                f"at this iteration, and the first one is 1.")
        if base != "ScaffoldGS" and args.voxel_size <= 0:
            bad(f"--voxel_size {args.voxel_size}: must be > 0; only ScaffoldGS can derive it from the "
                f"point cloud.")


def validate_painter_args(args, mode, base=None):
    def bad(msg):
        raise SystemExit(f"[train] {msg}")

    if mode != "vanilla" and base != "AuGS":
        start, window = resolve_phase_iters(args, mode)
        if window <= 0:
            bad(f"no room for the L1: --iterations {args.iterations} must exceed "
                f"--joint_start_iter {start} (window would be {window}). For a "
                f"short trial run lower both, e.g. --iterations 400 "
                f"--joint_start_iter 200 --l1_update_until 120.")
        end = l1_growth_end(args)
        if end >= window and float(getattr(args, "l1_prune_ratio", 0.0)) > 0.0:
            bad(f"the L1 would never stop growing: --l1_update_until {end} is not "
                f"inside its {window}-iteration window ({mode} mode), so the prune "
                f"scheduled there could not be final. Lower --l1_update_until "
                f"below {window}, or turn the prune off (--l1_prune_ratio 0).")

    pct = float(getattr(args, "l1_prune_ratio", 0.0))
    if not 0.0 <= pct < 1.0:
        bad(f"--l1_prune_ratio {pct}: 0.0 (off) <= pct < 1.0.")
    if args.l1_init_k < 1:
        bad(f"--l1_init_k {args.l1_init_k}: must be at least 1, it is the most points per seed splat.")
    m = float(getattr(args, "l1_init_points_mult", 1.0))
    if m <= 0.0:
        bad(f"--l1_init_points_mult {m}: must be > 0.")
    sh = int(getattr(args, "sh_degree", L0_MODEL_FLAGS["sh_degree"]))
    if base == "ScaffoldGS":
        if sh != L0_MODEL_FLAGS["sh_degree"]:
            bad(f"--sh_degree {sh}: ScaffoldGS predicts its colours with an MLP and has no SH.")
    elif base == "IBGS":
        if cli_has("--sh_degree") and not 0 <= sh <= 2:
            bad(f"--sh_degree {sh}: IBGS trains with 2 (its upstream default) or less.")
    elif base != "DBS" and not 0 <= sh <= 3:   # DBS has its own
        bad(f"--sh_degree {sh}: 0 <= degree <= 3.")
    device = getattr(args, "data_device", L0_MODEL_FLAGS["data_device"])
    if base == "AuGS" and device != L0_MODEL_FLAGS["data_device"]:
        bad(f"--data_device {device}: AuGS's 2D stage needs the images on cuda.")


# the shared parser's defaults; those of IBGS and DBS for sh_degree differ
L0_MODEL_FLAGS = {"images": "images", "sh_degree": 3, "data_device": "cuda"}


def l0_model_argv(args, skip=()):
    argv = []
    for name, default in L0_MODEL_FLAGS.items():
        value = getattr(args, name, default)
        if name not in skip and value != default:
            argv += [f"--{name}", str(value)]
    return argv


def l0_argv(args, iterations, skip=()):
    argv = ["-s", os.path.abspath(args.source_path),
            "-m", os.path.abspath(args.model_path),
            "--iterations", str(iterations)]
    if args.resolution != -1:
        argv += ["-r", str(args.resolution)]
    if args.eval:
        argv.append("--eval")
    return argv + l0_model_argv(args, skip)


# `arguments`: the original's. Layer 1's options are in the shared parser, so Layer 0 gets one of its own:
# names such as position_lr_init are in both. `knobs`: options that only the method's train.py adds.
def l0_params(args, iterations, arguments, knobs=()):
    parser = argparse.ArgumentParser(description="Training script parameters")
    lp = arguments.ModelParams(parser)
    op = arguments.OptimizationParams(parser)
    pp = arguments.PipelineParams(parser)
    l0_args = set_l0_options(parser.parse_args(l0_argv(args, iterations)), args)
    for k in knobs:
        setattr(l0_args, k, getattr(args, k))
    pipe = pp.extract(l0_args)
    pipe.accelerate = use_our_kernel(args.mode)
    return lp.extract(l0_args), op.extract(l0_args), pipe
