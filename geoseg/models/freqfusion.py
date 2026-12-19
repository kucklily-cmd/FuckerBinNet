"""FreqFusion at the D0 upsample, following TPAMI 2024.

Three generators, with the kernel sizes from the paper's ablation:
a 5x5 adaptive low-pass on the upsampled semantic feature, a 4-group
offset resampling, and a 3x3 adaptive high-pass on the boundary feature.
The low-pass center logit, the offset convolution, and the high-pass scale
start so the module reproduces the incoming features.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FreqFusion(nn.Module):
    def __init__(self, channels: int = 128, hidden: int = 32,
                 low_kernel: int = 5, high_kernel: int = 3,
                 offset_groups: int = 4, max_offset: float = 2.0,
                 use_low: bool = True, use_high: bool = True, use_offset: bool = True):
        super().__init__()
        if channels % offset_groups != 0:
            raise ValueError("channels must be divisible by offset groups")
        self.offset_groups = int(offset_groups)
        self.max_offset = float(max_offset)
        self.low_kernel = int(low_kernel)
        self.high_kernel = int(high_kernel)
        self.use_low = bool(use_low)
        self.use_high = bool(use_high)
        self.use_offset = bool(use_offset)
        self.reduce_sem = nn.Conv2d(channels, hidden, 1, bias=False)
        self.reduce_boundary = nn.Conv2d(channels, hidden, 1, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.low_pass = nn.Conv2d(hidden, low_kernel * low_kernel, 3, padding=1)
        self.offset = nn.Conv2d(hidden, offset_groups * 2, 3, padding=1)
        self.high_pass = nn.Conv2d(hidden, high_kernel * high_kernel, 3, padding=1)
        self.high_scale = nn.Parameter(torch.zeros(1))
        self._init_identity()

    def _init_identity(self):
        nn.init.zeros_(self.low_pass.weight)
        nn.init.zeros_(self.low_pass.bias)
        center = (self.low_kernel * self.low_kernel) // 2
        self.low_pass.bias.data[center] = 16.0
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.high_pass.weight)
        nn.init.zeros_(self.high_pass.bias)
        high_center = (self.high_kernel * self.high_kernel) // 2
        self.high_pass.bias.data[high_center] = 16.0

    def forward(self, semantic: torch.Tensor, boundary: torch.Tensor):
        context = self.fuse(torch.cat([
            self.reduce_sem(semantic), self.reduce_boundary(boundary),
        ], dim=1))
        semantic_out = semantic
        if self.use_low:
            semantic_out = _kernel(semantic, self.low_pass(context))
        if self.use_offset:
            semantic_out = _warp_groups(
                semantic_out, self.offset(context).tanh() * self.max_offset,
            )
        boundary_out = boundary
        if self.use_high:
            detail = boundary - _kernel(boundary, self.high_pass(context))
            boundary_out = boundary + self.high_scale * detail
        return semantic_out, boundary_out


def _kernel(feature: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = feature.shape
    weight = torch.softmax(logits, dim=1)
    k = int(weight.shape[1] ** 0.5)
    patches = F.unfold(feature, kernel_size=k, padding=k // 2)
    patches = patches.view(batch, channels, k * k, height * width)
    mixed = (patches * weight.view(batch, 1, k * k, height * width)).sum(dim=2)
    return mixed.view(batch, channels, height, width)


def _warp_groups(feature: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    groups = delta.shape[1] // 2
    parts = feature.chunk(groups, dim=1)
    warped = [_warp(part, delta[:, 2 * i:2 * i + 2]) for i, part in enumerate(parts)]
    return torch.cat(warped, dim=1)


def _warp(feature: torch.Tensor, delta_px: torch.Tensor) -> torch.Tensor:
    batch, _, height, width = feature.shape
    ys, xs = torch.meshgrid(
        torch.arange(height, device=feature.device, dtype=feature.dtype),
        torch.arange(width, device=feature.device, dtype=feature.dtype),
        indexing="ij",
    )
    ys = ys.unsqueeze(0).expand(batch, -1, -1)
    xs = xs.unsqueeze(0).expand(batch, -1, -1)
    sample_x = xs + delta_px[:, 0]
    sample_y = ys + delta_px[:, 1]
    grid = torch.stack([
        2.0 * sample_x / max(width - 1, 1) - 1.0,
        2.0 * sample_y / max(height - 1, 1) - 1.0,
    ], dim=-1)
    return F.grid_sample(
        feature, grid, mode="bilinear", padding_mode="border", align_corners=True,
    )
