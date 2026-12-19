"""HSNF: High-frequency Structure-Noise Fusion (Scheme-B HF innovation).

F_H mixes stable geometry (building/road edges) with volatile cues
(shadow speckle, glare). Unlike SFFNet/WFDViM (wavelet bands → CNN /
MDAF with low-frequency), HSNF stays inside the high-frequency stream:

  structure stream  — pooling + conv stack (illumination-stable contours)
  noise stream      — full-res conv stack (local clutter)
  fusion stack      — concat, convs, gates: keep structure, damp noise

Late fusion with the Mamba low branch is a separate conv stack in Block.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from geoseg.models.dual_branch_split import ConvBNReLU, ConvStack


class HSNF(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        hid = in_ch
        self.struct = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),
            ConvBNReLU(in_ch, hid, 3),
            ConvStack(hid, n=3),
            ConvBNReLU(hid, hid, 3),
        )
        self.noise = nn.Sequential(
            ConvBNReLU(in_ch, hid, 3),
            ConvStack(hid, n=3),
            ConvBNReLU(hid, hid, 3),
        )
        self.struct_gate = nn.Sequential(
            ConvBNReLU(hid, hid, 1),
            nn.Conv2d(hid, hid, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.noise_gate = nn.Sequential(
            ConvBNReLU(hid, hid, 1),
            nn.Conv2d(hid, hid, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            ConvBNReLU(hid * 2, hid, 1),
            ConvStack(hid, n=3),
            ConvBNReLU(hid, hid, 3),
        )
        self.head = nn.Sequential(
            ConvBNReLU(hid, out_ch, 1),
            ConvBNReLU(out_ch, out_ch, 3),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=True),
        )

    def forward(self, f_h: torch.Tensor) -> torch.Tensor:
        h, w = f_h.shape[-2:]
        s = F.interpolate(self.struct(f_h), size=(h, w), mode="bilinear", align_corners=False)
        n = self.noise(f_h)
        s = s * self.struct_gate(s)
        n = n * (1.0 - self.noise_gate(n))
        return self.head(self.fuse(torch.cat([s, n], dim=1)))


class LateFreqFusion(nn.Module):
    """Deprecated alias; Block now uses REIFM as the Ch.2 fusion module."""

    def __init__(self, ch: int):
        super().__init__()
        from geoseg.models.region_edge_fusion import REIFM
        self.core = REIFM(ch)

    def forward(self, y_l: torch.Tensor, y_h: torch.Tensor) -> torch.Tensor:
        return self.core(y_l, y_h)


HighFreqDenoiseBranch = HSNF
