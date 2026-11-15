import torch
from skimage.metrics import structural_similarity


def psnr(pred, gt):
    mse = torch.mean((pred.clamp(0, 1) - gt) ** 2)
    return (10 * torch.log10(1 / mse)).item()


def ssim(pred, gt):
    a = pred.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    b = gt.permute(1, 2, 0).cpu().numpy()
    return structural_similarity(a, b, channel_axis=2, data_range=1.0)
