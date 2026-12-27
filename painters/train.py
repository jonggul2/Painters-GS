import os
from argparse import ArgumentParser, Namespace

from painters.cfg_args import cfg_args_dict
from painters.run_io import get_logger, make_tb_writer, write_time_record
from painters.args import add_painter_args, check_paths, check_supported, parse_options, validate_painter_args
from painters.schedule import resolve_l1_schedule
from painters.kernels import use_our_kernel
from painters.residual.arguments import ModelParams, OptimizationParams, PipelineParams


# `config_dir`: per-scene JSON files
def painter_main(base, safe_state, training_vanilla, training_painters, joint_params_cls=None,
                 extra_args=None, post_parse=None, resolve_schedule=True, config_dir=None):
    import sys
    import time as _time
    import torch

    parser = ArgumentParser(description=f"{base} painter integration", allow_abbrev=False)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    mj = joint_params_cls(parser) if joint_params_cls is not None else None
    if extra_args is not None:
        extra_args(parser)
    add_painter_args(parser)
    args = parse_options(parser, base, sys.argv[1:], config_dir)
    check_paths(args, base)
    span = post_parse(args) if post_parse is not None else None
    check_supported(args, base, span or (1, args.iterations))

    model_path = args.model_path
    os.makedirs(model_path, exist_ok=True)
    logger = get_logger(model_path)
    args.base = args.base or base
    if resolve_schedule:
        resolve_l1_schedule(args, logger=logger)

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    lp_args = lp.extract(args)
    op_args = op.extract(args)
    pp_args = pp.extract(args)
    lp_args.l0_options = getattr(args, "l0_options", {})
    pp_args.accelerate = use_our_kernel(lp_args.mode)
    if mj is not None:
        for k, v in vars(mj.extract(args)).items():
            setattr(lp_args, k, v)
    validate_painter_args(args, lp_args.mode, base=base)

    logger.info(f"[{base}] mode={lp_args.mode} | accelerate={pp_args.accelerate}")

    _cfg_over = {"iterations": args.iterations, "source_path": os.path.abspath(args.source_path)}
    args_for_cfg = Namespace(**cfg_args_dict(base, args, parser,
                                             (lp, op, pp, mj), _cfg_over))
    with open(os.path.join(model_path, "cfg_args"), "w") as fp:
        fp.write(str(args_for_cfg))

    tb_writer = make_tb_writer(model_path)

    train_start_wall = _time.time()
    training = training_vanilla if lp_args.mode == "vanilla" else training_painters
    seconds = training(args, lp_args, op_args, pp_args, logger, tb_writer)
    wall_sec = _time.time() - train_start_wall

    l0_sec = round(seconds.get("l0_sec", 0.0), 1)
    joint_sec = round(seconds.get("joint_sec", 0.0), 1)
    total_sec = round(l0_sec + joint_sec, 1)
    logger.info(f"[{base}] train time: total={total_sec}s (L0={l0_sec}s "
                f"joint={joint_sec}s) | wall+load+save={wall_sec:.1f}s")
    write_time_record(args.model_path, lp_args.mode, args.iterations, total_sec,
                      l0_sec, joint_sec)
    logger.info("\nTraining complete.")
