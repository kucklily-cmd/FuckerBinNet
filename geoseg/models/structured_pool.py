"""Region-Structure Asymmetric Pooling (RSAP).

PPM already supplies isotropic multi-scale context before the spatial scan.
BGS previously built graph nodes with the same isotropic adaptive average,
which smears elongated urban objects (roads, building rows, car queues,
vegetation belts) into their neighbours.
"""
from __future__ import annotations
from typing import Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def strip_pool(x: torch.Tensor, size: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    gh, gw = size
    return (
        F.adaptive_avg_pool2d(x, (gh, 1)).expand(-1, -1, gh, gw),
        F.adaptive_avg_pool2d(x, (1, gw)).expand(-1, -1, gh, gw),
    )


def _init_first_branch_identity(conv: nn.Conv2d, n_branches: int) -> None:
    nn.init.zeros_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)
    out_c = conv.out_channels
    if conv.in_channels != out_c * n_branches:
        return
    conv.weight.data[:, :out_c, 0, 0] = torch.eye(
        out_c, device=conv.weight.device, dtype=conv.weight.dtype)


class AsymmetricGridPool(nn.Module):
    def __init__(self, channels: int, mode: str = 'rsap'):
        super().__init__()
        if mode not in ('avg', 'rsap', 'strip', 'max'):
            raise ValueError(f'unknown pool mode: {mode}')
        self.mode = mode
        self.channels = channels
        self.region_fuse = None
        self.boundary_fuse = None
        if mode == 'avg':
            return
        n = 2 if mode == 'strip' else (1 if mode == 'max' else 3)
        self.region_fuse = nn.Conv2d(channels * n, channels, 1, bias=True)
        self.boundary_fuse = nn.Conv2d(channels * n, channels, 1, bias=True)
        self.reset_init()

    def reset_init(self):
        if self.region_fuse is None:
            return
        n = self.region_fuse.in_channels // self.channels
        _init_first_branch_identity(self.region_fuse, n)
        _init_first_branch_identity(self.boundary_fuse, n)

    def _fuse(self, conv: Optional[nn.Conv2d], branches: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(branches) == 1:
            return branches[0]
        return conv(torch.cat(list(branches), dim=1))

    def _region_branches(self, x: torch.Tensor, size: Tuple[int, int]):
        if self.mode == 'avg':
            return (F.adaptive_avg_pool2d(x, size),)
        if self.mode == 'max':
            return (F.adaptive_max_pool2d(x, size),)
        h_s, v_s = strip_pool(x, size)
        if self.mode == 'strip':
            return (h_s, v_s)
        return (F.adaptive_avg_pool2d(x, size), h_s, v_s)

    def _boundary_branches(self, x: torch.Tensor, size: Tuple[int, int]):
        if self.mode == 'avg':
            return (F.adaptive_avg_pool2d(x, size),)
        if self.mode == 'max':
            return (F.adaptive_max_pool2d(x, size),)
        h_s, v_s = strip_pool(x, size)
        if self.mode == 'strip':
            return (h_s, v_s)
        return (F.adaptive_max_pool2d(x, size), h_s, v_s)

    def forward(self, region, boundary, size):
        return (
            self._fuse(self.region_fuse, self._region_branches(region, size)),
            self._fuse(self.boundary_fuse, self._boundary_branches(boundary, size)),
        )


class RegionStructureContext(nn.Module):
    def __init__(self, channels: int, local_k: int = 3):
        super().__init__()
        self.local_k = local_k
        self.fuse = nn.Conv2d(channels * 3, channels, 1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.reset_init()

    def reset_init(self):
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)
        with torch.no_grad():
            self.gamma.zero_()

    def forward(self, x: torch.Tensor, boundary: Optional[torch.Tensor] = None) -> torch.Tensor:
        pad = self.local_k // 2
        local = F.avg_pool2d(x, kernel_size=self.local_k, stride=1, padding=pad)
        h_s, v_s = strip_pool(x, x.shape[-2:])
        delta = self.fuse(torch.cat([local, h_s, v_s], dim=1))
        if boundary is not None:
            if boundary.shape[-2:] != x.shape[-2:]:
                boundary = F.interpolate(
                    boundary, size=x.shape[-2:], mode='bilinear', align_corners=False)
            edge = boundary if boundary.shape[1] == 1 else boundary.abs().mean(dim=1, keepdim=True)
            delta = delta * (1.0 - 0.5 * edge.clamp(0.0, 1.0))
        return x + self.gamma * delta
