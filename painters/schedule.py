import copy


# --layer1_<name> becomes <name>
def make_layer1_opt(opt, max_steps, update_until):
    layer1_opt = copy.copy(opt)
    for k in vars(opt):
        if k.endswith("_lr_max_steps") and k != "position_lr_max_steps":
            setattr(layer1_opt, k, max_steps)
    layer1_opt.update_until = update_until
    for k, v in vars(opt).items():
        if k.startswith("layer1_") and v is not None and v != -1.0:
            setattr(layer1_opt, k[len("layer1_"):], v)
    return layer1_opt


# anchors that grow after the last iteration would never be trained
def resolve_l1_schedule(args, logger=None):
    if str(getattr(args, "mode", "")) == "painters":
        window = int(args.iterations) - int(args.joint_start_iter)
        if window > 0 and int(args.l1_update_until) > window:
            if logger:
                logger.info("[SCHEDULE] growth end %d is past the %d-iteration window "
                            "-- clamped" % (int(args.l1_update_until), window))
            args.l1_update_until = window


def l1_growth_end(dataset):
    return int(getattr(dataset, "l1_update_until", 10000))


def resolve_phase_iters(args, mode):
    if mode == "painters":
        start = int(getattr(args, "joint_start_iter", 0))
        return start, int(args.iterations) - start
    raise ValueError("residual training needs --mode painters; got %r" % (mode,))
