"""Pyramid Frequency Separation Module (PFSM).

Remote-sensing style split: conv stacks + multi-scale pooling (HLFD-Net /
PPM idea), not an FFT radius or Haar one-liner.

Low path  = pooled global context (illumination-stable mass)
High path = full-resolution conv residual (edges + volatile texture)
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, d: int = 1):
        pad = ((k - 1) * d) // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, padding=pad, dilation=d, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )


class ConvStack(nn.Sequential):
    def __init__(self, ch: int, n: int = 3, k: int = 3, d: int = 1):
        layers = [ConvBNReLU(ch, ch, k, d=d) for _ in range(n)]
        super().__init__(*layers)


class PFSM(nn.Module):
    """Conv-pool frequency separator. Input F → (F_L, F_H), same HxW."""

    def __init__(self, in_ch: int, hid: int = None):
        super().__init__()
        hid = int(hid or in_ch)
        self.stem = ConvStack(in_ch, n=2)
        self.low_pre = ConvBNReLU(in_ch, hid, 3)
        self.pool1 = nn.AdaptiveAvgPool2d(1)
        self.pool2 = nn.AdaptiveAvgPool2d(2)
        self.pool4 = nn.AdaptiveAvgPool2d(4)
        self.low_p1 = nn.Sequential(
            nn.Conv2d(hid, hid, kernel_size=1, bias=True),
            nn.ReLU6(inplace=True),
        )
        self.low_p2 = ConvBNReLU(hid, hid, 3)
        self.low_p4 = ConvBNReLU(hid, hid, 3)
        self.low_fuse = nn.Sequential(
            ConvBNReLU(hid * 3, hid, 1),
            ConvStack(hid, n=2),
            nn.Conv2d(hid, in_ch, kernel_size=1, bias=True),
        )
        self.high_pre = ConvStack(in_ch, n=3)
        self.high_fuse = nn.Sequential(
            ConvBNReLU(in_ch * 2, in_ch, 1),
            ConvStack(in_ch, n=2),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        h, w = x.shape[-2:]
        z = self.low_pre(x)
        l1 = F.interpolate(self.low_p1(self.pool1(z)), (h, w), mode="bilinear", align_corners=False)
        l2 = F.interpolate(self.low_p2(self.pool2(z)), (h, w), mode="bilinear", align_corners=False)
        l4 = F.interpolate(self.low_p4(self.pool4(z)), (h, w), mode="bilinear", align_corners=False)
        f_l = self.low_fuse(torch.cat([l1, l2, l4], dim=1))
        f_h = self.high_fuse(torch.cat([self.high_pre(x), x - f_l], dim=1))
        return f_l, f_h


# Back-compat for Block import.
SemanticStyleSplit = PFSM
