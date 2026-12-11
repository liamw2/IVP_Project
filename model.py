import torch
import torch.nn as nn
import torch.nn.functional as F


def sobel_edge(x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device)
    kernel = torch.stack([kx, kx.t()]).unsqueeze(1)
    gray = x.mean(dim=1, keepdim=True)
    grad = F.conv2d(gray, kernel, padding=1)
    return torch.sqrt((grad ** 2).sum(dim=1, keepdim=True) + 1e-6)


def backward_warp(img, flow):
    """Sample img at (x + flow_x, y + flow_y) with bilinear interpolation. flow is in pixels."""
    B, _, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=img.device, dtype=img.dtype),
                            torch.arange(W, device=img.device, dtype=img.dtype), indexing="ij")
    x = xs.unsqueeze(0) + flow[:, 0]
    y = ys.unsqueeze(0) + flow[:, 1]
    grid = torch.stack([2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(),
                                   nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(),)

    def forward(self, x):
        return self.block(x)


class MiniVFI(nn.Module):
    """v0: predicts a residual that is added to the linear blend."""

    def __init__(self, use_edge=True):
        super().__init__()
        self.use_edge = use_edge
        in_ch = 4 if use_edge else 3

        self.enc1 = ConvBlock(in_ch, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)

        self.fuse1 = ConvBlock(64, 32)
        self.fuse2 = ConvBlock(128, 64)
        self.fuse3 = ConvBlock(256, 128)

        self.dec2 = ConvBlock(192, 64)
        self.dec1 = ConvBlock(96, 32)
        self.out = nn.Conv2d(32, 3, kernel_size=1)

        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def encode(self, x):
        if self.use_edge:
            x = torch.cat([x, sobel_edge(x)], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        return e1, e2, e3

    def decode(self, f0, f1):
        a1, a2, a3 = self.encode(f0)
        b1, b2, b3 = self.encode(f1)

        m1 = self.fuse1(torch.cat([a1, b1], dim=1))
        m2 = self.fuse2(torch.cat([a2, b2], dim=1))
        m3 = self.fuse3(torch.cat([a3, b3], dim=1))

        d2 = self.dec2(torch.cat([self.up(m3), m2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), m1], dim=1))
        return d1

    def forward(self, f0, f1):
        return (f0 + f1) / 2 + self.out(self.decode(f0, f1))


class MiniVFIFlow(MiniVFI):
    """Method A: same network as v0, but the head predicts motion instead of a residual. Output channels: flow to frame 0 (2), flow to frame 1 (2), blending weight (1). Each input frame is warped along its flow with bilinear sampling, and the two warped frames are mixed by the blending weight. """

    def __init__(self, use_edge=True):
        super().__init__(use_edge)
        self.out = nn.Conv2d(32, 5, kernel_size=1)
        # Zero init: flows start at 0 and the weight at 0.5, so the first prediction is the linear blend.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def synthesize(self, f0, f1):
        o = self.out(self.decode(f0, f1))
        flow0, flow1 = o[:, 0:2], o[:, 2:4]
        mask = torch.sigmoid(o[:, 4:5])
        warped0 = backward_warp(f0, flow0)
        warped1 = backward_warp(f1, flow1)
        pred = mask * warped0 + (1 - mask) * warped1
        return pred, flow0, flow1, mask, warped0, warped1

    def forward(self, f0, f1):
        return self.synthesize(f0, f1)[0]