from bases.ScaffoldGS.utils.general_utils import get_expon_lr_func


# -1: --l0_lr_scale
def l0_scale(dataset, field):
    v = getattr(dataset, field, -1.0)
    return v if v >= 0 else dataset.l0_lr_scale


# `extra`: (parameter group, dataset field) pairs besides the five shared ones
def apply_joint_lr_scaling(gaussians, dataset, extra=()):
    position_lr_max_steps = dataset.l0_options.get("position_lr_max_steps", 30_000)
    s_xyz = l0_scale(dataset, "l0_xyz_lr_scale")
    s_feat = l0_scale(dataset, "l0_feature_lr_scale")
    s_op = l0_scale(dataset, "l0_opacity_lr_scale")
    s_scl = l0_scale(dataset, "l0_scaling_lr_scale")
    s_rot = l0_scale(dataset, "l0_rotation_lr_scale")
    s_extra = tuple(l0_scale(dataset, field) for _group, field in extra)
    scale_map = {"f_dc": s_feat, "f_rest": s_feat,
                 "opacity": s_op, "scaling": s_scl, "rotation": s_rot}
    scale_map.update((group, s) for (group, _field), s in zip(extra, s_extra))
    for pg in gaussians.optimizer.param_groups:
        if pg["name"] in scale_map:
            pg["lr"] = pg["lr"] * scale_map[pg["name"]]
    cur_init = gaussians.xyz_scheduler_args(0)
    cur_final = gaussians.xyz_scheduler_args(10**9)
    gaussians.xyz_scheduler_args = get_expon_lr_func(
        lr_init=cur_init * s_xyz, lr_final=cur_final * s_xyz,
        lr_delay_mult=0.01, max_steps=position_lr_max_steps)
    return (s_xyz, s_feat, s_op, s_scl, s_rot) + s_extra
