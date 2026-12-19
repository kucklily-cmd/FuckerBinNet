"""REIFM: Region-Edge Interactive Fusion Module (thesis Ch.2).

Pain point: add/concat dumps high-frequency noise onto Mamba region features
and blurs true edges (FAFFM / GHFFM / FDM-Net).

REIFM is bidirectional and conv/pool based — not FFT cross-attention (FAFFM),
not DWT mutual bands (WFIFM), not deformable offsets (CFAM), not Mamba
state-parameter modulation (MDFFM).

  1. Region stream (from F_L / Mamba): pool + conv → semantic gate on F_H
     (keep real contours, drop shadow/glare false edges).
  2. Edge stream (from F_H / HSNF): conv stack → gated residual on F_L
     (sharpen buildings/roads without rewriting the region).
  3. Fuse stack: concat the two refined maps, convs → output.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from geoseg.models.dual_branch_split import ConvBNReLU, ConvStack


class REIFM(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        hid = ch
        self.region = nn.Sequential(
            ConvBNReLU(ch, hid, 3),
            nn.AvgPool2d(kernel_size=2, stride=2),
            ConvStack(hid, n=3),
            ConvBNReLU(hid, hid, 3),
        )
        self.edge = nn.Sequential(
            ConvBNReLU(ch, hid, 3),
            ConvStack(hid, n=3),
            ConvBNReLU(hid, hid, 3),
        )
        self.sem_gate = nn.Sequential(
            ConvBNReLU(hid, hid, 1),
            nn.Conv2d(hid, hid, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.edge_gate = nn.Sequential(
            ConvBNReLU(hid, hid, 1),
            nn.Conv2d(hid, hid, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.lf_update = ConvStack(hid, n=2)
        self.hf_update = ConvStack(hid, n=2)
        self.fuse = nn.Sequential(
            ConvBNReLU(hid * 2, hid, 1),
            ConvStack(hid, n=3),
            ConvBNReLU(hid, ch, 3),
        )

    def forward(self, y_l: torch.Tensor, y_h: torch.Tensor) -> torch.Tensor:
        h, w = y_l.shape[-2:]
        region = F.interpolate(self.region(y_l), size=(h, w), mode="bilinear", align_corners=False)
        edge = self.edge(y_h)
        # LF → HF: region semantics suppress false high-frequency.
        y_h_hat = self.hf_update(y_h * self.sem_gate(region) + edge)
        # HF → LF: true edges sharpen the region without a raw residual add.
        y_l_hat = self.lf_update(y_l + self.edge_gate(edge) * edge)
        return self.fuse(torch.cat([y_l_hat, y_h_hat], dim=1))


LateFreqFusion = REIFM
