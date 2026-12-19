"""Low-frequency semantic branch: conv context stack + existing DSPP+Mamba.

HLFD-Net / WFDViM pattern: a deep low-frequency CNN feeds a global model.
The global model here is the already-validated MambaLayer (PPM/DSPP + Mamba).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from geoseg.models.dual_branch_split import ConvBNReLU, ConvStack


class LowFreqSemanticBranch(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pre = nn.Sequential(
            ConvBNReLU(in_ch, in_ch, 3),
            ConvStack(in_ch, n=3),
            ConvBNReLU(in_ch, in_ch, 3, d=2),
            ConvBNReLU(in_ch, in_ch, 3),
        )
        self.post = nn.Sequential(
            ConvBNReLU(out_ch, out_ch, 1),
            ConvBNReLU(out_ch, out_ch, 3),
        )
        self.skip = nn.Sequential(
            ConvBNReLU(in_ch, out_ch, 1),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.skip[-1].weight)
        nn.init.zeros_(self.skip[-1].bias)

    def prepare(self, f_l: torch.Tensor) -> torch.Tensor:
        return self.pre(f_l)

    def fuse_skip(self, f_l: torch.Tensor, y_mamba: torch.Tensor) -> torch.Tensor:
        return self.post(y_mamba + self.skip(f_l))
