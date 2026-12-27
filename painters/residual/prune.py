import torch

from painters.residual.model import generate_neural_gaussians, prefilter_voxel, render as render_l1


def prune_iter(opt, iterations):
    it = int(opt.update_until)
    if it >= int(iterations):
        raise ValueError(
            f"[CONTRIB-PRUNE] this phase never stops growing: update_until={it} "
            f">= iterations={int(iterations)}, so a prune there could not be "
            "final. Lower the densify cutoff for this phase.")
    return it


def contrib_prune_layer(layer1, scene, pipe, background, pct, logger=None, tag="joint"):
    with torch.no_grad():
        _contrib_prune_impl(layer1, scene, pipe, background, pct, logger, tag)


def _contrib_prune_impl(layer1, scene, pipe, background, pct, logger, tag):
    n_anchors, n_offsets = layer1.get_anchor.shape[0], layer1.n_offsets
    mass = torch.zeros(n_anchors * n_offsets, device="cuda")
    saved = []
    for group in layer1.optimizer.param_groups:
        for param in group["params"]:
            saved.append((param, param.requires_grad))
            param.requires_grad_(False)
    for view in scene.getTrainCameras():
        visible_mask = prefilter_voxel(view, layer1, pipe, background)
        if int(visible_mask.sum().item()) == 0:
            continue
        with torch.no_grad():
            out = generate_neural_gaussians(view, layer1, visible_mask, is_training=True)
        n_gaussians = out[0].shape[0]
        if n_gaussians == 0:
            continue
        selection_mask = out[6]
        indices = torch.arange(n_anchors * n_offsets, device="cuda")
        visible_indices = indices[visible_mask.unsqueeze(1).repeat(1, n_offsets).view(-1)][selection_mask]
        colors = torch.zeros(n_gaussians, 3, device="cuda", requires_grad=True)
        with torch.enable_grad():
            render_pkg = render_l1(view, layer1, pipe, background,
                                   visible_mask=visible_mask, override_color=colors)
            render_pkg["render"].sum().backward()
        mass[visible_indices] += colors.grad.abs().sum(1)
    for param, requires_grad in saved:
        param.requires_grad_(requires_grad)
        param.grad = None
    anchor_mass = mass.view(n_anchors, n_offsets).sum(1)
    threshold = torch.quantile(anchor_mass, pct)
    prune_mask = anchor_mass <= threshold
    label = "pct=%s" % pct
    if bool(prune_mask.all()) and logger:
        logger.info(f"[CONTRIB-PRUNE:{tag}] every anchor selected ({label}) -- skipped")
    if bool(prune_mask.any()) and int(prune_mask.sum().item()) < n_anchors:
        keep = ~prune_mask
        layer1.offset_gradient_accum = layer1.offset_gradient_accum.view(
            [-1, n_offsets])[keep].view([-1, 1])
        layer1.offset_denom = layer1.offset_denom.view([-1, n_offsets])[keep].view([-1, 1])
        layer1.opacity_accum = layer1.opacity_accum[keep]
        layer1.anchor_demon = layer1.anchor_demon[keep]
        layer1.prune_anchor(prune_mask)
        if logger:
            logger.info(f"[CONTRIB-PRUNE:{tag}] pruned {int(prune_mask.sum().item())}/{n_anchors} "
                        f"anchors ({label}) -> {layer1.get_anchor.shape[0]}")
