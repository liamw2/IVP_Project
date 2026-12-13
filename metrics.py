import torch
from skimage.metrics import structural_similarity

from model import sobel_edge


def psnr(pred, gt):
    mse = torch.mean((pred.clamp(0, 1) - gt) ** 2)
    return (10 * torch.log10(1 / mse)).item()


def ssim(pred, gt):
    a = pred.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    b = gt.permute(1, 2, 0).cpu().numpy()
    return structural_similarity(a, b, channel_axis=2, data_range=1.0)


def edge_psnr(pred, gt):
    """PSNR on the 10% strongest edge pixels of gt"""
    edges = sobel_edge(gt.unsqueeze(0))[0, 0]
    mask = edges >= torch.quantile(edges.flatten(), 0.9)
    mse = ((pred.clamp(0, 1) - gt) ** 2)[:, mask].mean()
    return (10 * torch.log10(1 / mse)).item()


def grad_error(pred, gt):
    """mean |sobel(pred) - sobel(gt)|, lower is better"""
    ep = sobel_edge(pred.clamp(0, 1).unsqueeze(0))
    eg = sobel_edge(gt.unsqueeze(0))
    return (ep - eg).abs().mean().item()
