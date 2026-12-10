import torch
import torch.nn as nn
import torch.nn.functional as F


def sobel_edge(x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device)
    kernel = torch.stack([kx, kx.t()]).unsqueeze(1)
    gray = x.mean(dim=1, keepdim=True)
    grad = F.conv2d(gray, kernel, padding=1)
    return torch.sqrt((grad ** 2).sum(dim=1, keepdim=True) + 1e-6)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(),
                                   nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(),)

    def forward(self, x):
        return self.block(x)


class MiniVFI(nn.Module):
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

    def forward(self, f0, f1):
        a1, a2, a3 = self.encode(f0)
        b1, b2, b3 = self.encode(f1)

        m1 = self.fuse1(torch.cat([a1, b1], dim=1))
        m2 = self.fuse2(torch.cat([a2, b2], dim=1))
        m3 = self.fuse3(torch.cat([a3, b3], dim=1))

        d2 = self.dec2(torch.cat([self.up(m3), m2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), m1], dim=1))
        return (f0 + f1) / 2 + self.out(d1)