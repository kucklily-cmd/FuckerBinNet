"""Large selective kernel from LSKNet (Li et al., ICCV 2023).

Two depth-wise kernels (5x5, then 7x7 dilation 3) give receptive
fields of 5 and 23 cells. A spatial gate chooses between them.
The output projection is zero-initialized.
"""
import torch
from torch import nn


class LargeSelectiveKernel(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dw1 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.dw2 = nn.Conv2d(
            channels, channels, 7, padding=9, dilation=3, groups=channels, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(channels)
        self.mix1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.mix2 = nn.Conv2d(channels, channels, 1, bias=False)
        self.select = nn.Conv2d(2, 2, 7, padding=3)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat):
        near = self.bn1(self.dw1(feat))
        far = self.bn2(self.dw2(near))
        near = self.mix1(near)
        far = self.mix2(far)
        pooled = torch.cat((near, far), dim=1)
        descriptor = torch.cat((
            pooled.mean(dim=1, keepdim=True),
            pooled.amax(dim=1, keepdim=True),
        ), dim=1)
        gate = self.select(descriptor).sigmoid()
        selected = near * gate[:, :1] + far * gate[:, 1:]
        return self.proj(selected)
