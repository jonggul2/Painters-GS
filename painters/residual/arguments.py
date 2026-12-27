from bases.ScaffoldGS import arguments as _upstream


class ParamGroup(_upstream.ParamGroup):
    def add_fields(self):
        pass

    # upstream's groups set their fields before this __init__, so add_fields() can still add to them
    def __init__(self, parser, name, fill_none=False):
        self.add_fields()
        super().__init__(parser, name, fill_none)

    def extract(self, args):
        group = super().extract(args)
        for key, value in vars(self).items():
            attr_name = key[1:] if key.startswith("_") else key
            if not hasattr(group, attr_name):
                setattr(group, attr_name, value)
        return group


class ModelParams(_upstream.ModelParams, ParamGroup):
    def add_fields(self):
        self.appearance_dim = 0
        # this order is the one of cfg_args
        self.base = ""
        self.mode = "painters"
        self.joint_start_iter = 15000
        self.l0_lr_scale = 0.1
        self.sigmoid_scale = 1.0
        self.l1_init_k = 1
        self.l1_init_points_mult = 1.0
        self.l1_update_until = 10000
        self.l1_init_clamp = 10.0
        self.l1_prune_ratio = 0.0


class PipelineParams(_upstream.PipelineParams, ParamGroup):
    pass


class OptimizationParams(_upstream.OptimizationParams, ParamGroup):
    def add_fields(self):
        self.lambda_scaling_reg = 0.01

        self.layer1_position_lr_init      = 0.0
        self.layer1_position_lr_final     = 0.0
        self.layer1_position_lr_max_steps = 30_000
        self.layer1_densify_grad_threshold = 0.0002
        self.layer1_start_stat           = 500
        self.layer1_update_from          = 1500
        self.layer1_update_interval      = 100
        self.layer1_min_opacity          = 0.005
        self.layer1_success_threshold    = 0.8
        self.layer1_offset_lr_init       = 0.02
        self.layer1_offset_lr_final      = 0.0002
        self.layer1_feature_lr           = 0.0075
        self.layer1_opacity_lr           = 0.02
        self.layer1_scaling_lr           = 0.007
        self.layer1_rotation_lr          = 0.002
        self.layer1_mlp_opacity_lr_init  = 0.002
        self.layer1_mlp_opacity_lr_final = 0.00002
        self.layer1_mlp_cov_lr_init      = 0.004
        self.layer1_mlp_cov_lr_final     = 0.004
        self.layer1_mlp_color_lr_init    = 0.004
        self.layer1_mlp_color_lr_final   = 0.000025
