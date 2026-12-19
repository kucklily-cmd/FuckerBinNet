"""Rectangular axial context from CGRSeg (Ni et al., arXiv 2024).

Horizontal and vertical pooling form a rectangle, then strip convolutions
calibrate that rectangle. The output projection is zero-initialized.
"""
import torch
from torch import nn


class RectangularContext(nn.Module):
    def __init__(self, channels, kernel=9):
        super().__init__()
        pad = kernel // 2
        self.pre = nn.Conv2d(channels, channels, 1, bias=False)
        self.horizontal = nn.Conv2d(
            channels, channels, (1, kernel), padding=(0, pad), groups=channels, bias=False,
        )
        self.vertical = nn.Conv2d(
            channels, channels, (kernel, 1), padding=(pad, 0), groups=channels, bias=False,
        )
        self.norm = nn.BatchNorm2d(channels)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat):
        mapped = self.pre(feat)
        horizontal = mapped.mean(dim=3, keepdim=True)
        vertical = mapped.mean(dim=2, keepdim=True)
        rectangle = horizontal + vertical
        rectangle = self.horizontal(rectangle)
        rectangle = torch.relu(self.norm(rectangle))
        rectangle = self.vertical(rectangle)
        return self.proj(rectangle)
