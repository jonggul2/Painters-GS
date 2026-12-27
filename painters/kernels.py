# vanilla: the original's kernel and SSIM
def use_our_kernel(mode):
    return mode != "vanilla"


def fused_ssim_wrapper(image, gt_image):
    from fused_ssim import fused_ssim
    return fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))


def ssim_loss_for(mode, upstream_ssim):
    return upstream_ssim if mode == "vanilla" else fused_ssim_wrapper
