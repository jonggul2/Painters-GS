import importlib

import torch

from painters import loader

# a gsplat imports itself by name
loader.install()


def _per_gauss_function(_C):
    class RasterizeToPixelsPerGauss(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            *inputs, backgrounds, masks = args[:-6]
            width, height, tile_size, isect_offsets, flatten_ids, absgrad = args[-6:]
            n_isects = flatten_ids.numel()
            flat = isect_offsets.reshape(-1)
            ends = torch.cat([flat[1:], flat.new_tensor([n_isects])])
            per_tile = ((ends - flat + 31) // 32).clamp(min=0).to(torch.int32)
            offs = torch.cumsum(per_tile, 0).to(torch.int32)
            num_buckets = int(offs[-1].item()) if offs.numel() else 0
            b2t = torch.repeat_interleave(
                torch.arange(per_tile.numel(), device=per_tile.device,
                             dtype=torch.int32), per_tile.long())
            (render_colors, render_alphas, last_ids, *extra,
             sampled_T, sampled_ar, max_contrib) = _C.rasterize_to_pixels_fwd_fast(
                *inputs, backgrounds, masks,
                width, height, tile_size, isect_offsets, flatten_ids,
                offs, num_buckets,
            )
            ctx._pg = (offs, b2t, sampled_T, sampled_ar, max_contrib)
            ctx.save_for_backward(
                *inputs, backgrounds, masks,
                isect_offsets, flatten_ids, render_alphas, last_ids,
                render_colors,
            )
            ctx.width, ctx.height, ctx.tile_size, ctx.absgrad = (
                width, height, tile_size, absgrad)
            render_alphas = render_alphas.float()
            return render_colors, render_alphas, *extra

        @staticmethod
        def backward(ctx, v_render_colors, v_render_alphas, *_):
            (*inputs, backgrounds, masks,
             isect_offsets, flatten_ids, render_alphas, last_ids, render_colors) = ctx.saved_tensors
            width, height, tile_size, absgrad = ctx.width, ctx.height, ctx.tile_size, ctx.absgrad

            offs, b2t, sampled_T, sampled_ar, max_contrib = ctx._pg
            v_means2d_abs, *v_inputs = _C.rasterize_to_pixels_bwd_fast(
                *inputs, backgrounds, masks,
                width, height, tile_size, isect_offsets, flatten_ids,
                render_colors, render_alphas, last_ids,
                offs, b2t, sampled_T, sampled_ar, max_contrib,
                v_render_colors.contiguous(), v_render_alphas.contiguous(),
                absgrad,
            )
            if absgrad:
                inputs[0].absgrad = v_means2d_abs
            if ctx.needs_input_grad[len(inputs)]:
                v_backgrounds = (
                    v_render_colors * (1.0 - render_alphas).float()
                ).sum(dim=(1, 2))
            else:
                v_backgrounds = None
            return (*v_inputs, v_backgrounds, None, None, None, None, None, None, None)

    return RasterizeToPixelsPerGauss


def make_rasterization(package):
    rendering = importlib.import_module(package + ".rendering")
    wrapper = importlib.import_module(package + ".cuda._wrapper")
    _C = importlib.import_module(package + ".cuda._backend")._C
    rasterize_to_pixels_per_gauss = loader.with_globals(
        wrapper.rasterize_to_pixels, _RasterizeToPixels=_per_gauss_function(_C))

    @torch.no_grad()
    def isect_tiles_accutile(conics, opacities, betas, *args, **kw):
        extra = [t if t is None else t.contiguous() for t in (conics, opacities, betas)]
        fn = loader.with_globals(
            wrapper.isect_tiles.__wrapped__,
            _make_lazy_cuda_func=lambda name: lambda *a: _C.isect_tiles_accutile(*a[:5], *extra, *a[5:]))
        return fn(*args, **kw)

    def rasterization(*, viewmats, opacities, accutile=False, per_gauss=False, **kw):
        names = {}
        if accutile:
            if kw.get("packed", True) or kw.get("rasterize_mode", "classic") != "classic":
                raise NotImplementedError("accutile needs packed=False and rasterize_mode='classic'")
            conics = []

            def fully_fused_projection(*args, **kwargs):
                out = wrapper.fully_fused_projection(*args, **kwargs)
                conics.append(out[3])
                return out

            def isect_tiles(*args, **kwargs):
                C = viewmats.shape[0]
                betas = kw["betas"].expand(C, -1) if "betas" in kw else None
                return isect_tiles_accutile(conics[0], opacities.expand(C, -1), betas, *args, **kwargs)

            names.update(fully_fused_projection=fully_fused_projection, isect_tiles=isect_tiles)
        if per_gauss:
            names.update(rasterize_to_pixels=rasterize_to_pixels_per_gauss)
        fn = loader.with_globals(rendering.rasterization, **names) if names else rendering.rasterization
        return fn(viewmats=viewmats, opacities=opacities, **kw)

    return rasterization
