import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d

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


def local_correlation(f0, f1, max_disp=4):
    """Cost volume: correlation between f0 and f1 shifted by up to max_disp pixels in each direction."""
    B, C, H, W = f0.shape
    f1p = F.pad(f1, [max_disp] * 4)
    corr = []
    for dy in range(2 * max_disp + 1):
        for dx in range(2 * max_disp + 1):
            corr.append((f0 * f1p[:, :, dy:dy + H, dx:dx + W]).mean(dim=1, keepdim=True))
    return F.leaky_relu(torch.cat(corr, dim=1), 0.1)


def soft_clamp(x, limit):
    return limit * torch.tanh(x / limit)


class MiniVFIDeform(MiniVFI):
    """Method B ("PDWN-lite"): v0 plus coarse-to-fine deformable alignment before fusion. At 1/4 resolution, offsets for both frames are predicted from their features and a local cost volume, and each frame's features are aligned with a deformable convolution.
    The offsets are upsampled to 1/2 resolution, refined, and used to align the features there. Full-resolution features and the output head are the same as in v0.
    """

    def __init__(self, use_edge=True, max_disp=4):
        super().__init__(use_edge)
        self.max_disp = max_disp
        n_off = 2 * 3 * 3  # (dy, dx) for each position of a 3x3 kernel

        corr_ch = (2 * max_disp + 1) ** 2
        self.offset3 = nn.Sequential(nn.Conv2d(128 + 128 + corr_ch, 64, kernel_size=3, padding=1), nn.ReLU(),
                                     nn.Conv2d(64, 2 * n_off, kernel_size=3, padding=1))
        self.offset2 = nn.Sequential(nn.Conv2d(64 + 64 + 2 * n_off, 32, kernel_size=3, padding=1), nn.ReLU(),
                                     nn.Conv2d(32, 2 * n_off, kernel_size=3, padding=1))
        # Zero init: offsets start at 0, so the deformable convolutions start as ordinary convolutions.
        for head in (self.offset3[-1], self.offset2[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.align3 = DeformConv2d(128, 128, kernel_size=3, padding=1)
        self.align2 = DeformConv2d(64, 64, kernel_size=3, padding=1)

    def align(self, f0, f1):
        a1, a2, a3 = self.encode(f0)
        b1, b2, b3 = self.encode(f1)

        # 1/4 resolution: offsets from features and cost volume (limit: 8 px = 32 px at full resolution)
        corr = local_correlation(a3, b3, self.max_disp)
        off3 = soft_clamp(self.offset3(torch.cat([a3, b3, corr], dim=1)), 8.0)
        off3_0, off3_1 = off3.chunk(2, dim=1)
        al3_0, al3_1 = self.align3(a3, off3_0), self.align3(b3, off3_1)

        # 1/2 resolution: upsample the offsets (values x2) and refine them
        up = F.interpolate(off3, scale_factor=2, mode="bilinear", align_corners=False) * 2
        off2 = soft_clamp(up + self.offset2(torch.cat([a2, b2, up], dim=1)), 16.0)
        off2_0, off2_1 = off2.chunk(2, dim=1)
        al2_0, al2_1 = self.align2(a2, off2_0), self.align2(b2, off2_1)

        return (a1, al2_0, al3_0), (b1, al2_1, al3_1), off3, off2

    def decode(self, f0, f1):
        (a1, a2, a3), (b1, b2, b3), _, _ = self.align(f0, f1)

        m1 = self.fuse1(torch.cat([a1, b1], dim=1))
        m2 = self.fuse2(torch.cat([a2, b2], dim=1))
        m3 = self.fuse3(torch.cat([a3, b3], dim=1))

        d2 = self.dec2(torch.cat([self.up(m3), m2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), m1], dim=1))
        return d1

    def offsets(self, f0, f1):
        """For visualization: mean offset (in full-resolution pixels) of frame 0 at 1/2 resolution."""
        _, _, _, off2 = self.align(f0, f1)
        off0 = off2[:, :18].view(off2.shape[0], 9, 2, *off2.shape[-2:]).mean(dim=1)
        return off0 * 2