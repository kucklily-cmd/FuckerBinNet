"""Synchronized RGB+nDSM test-time augmentation for d4 multiscale."""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F
import ttach as tta


def _flip_tensor(x: torch.Tensor, flip_dim: int) -> torch.Tensor:
    return torch.flip(x, dims=[flip_dim])


def _scale_resize(x: torch.Tensor, scale: float, size: Tuple[int, int]) -> torch.Tensor:
    if scale != 1.0:
        h = int(x.shape[-2] * scale)
        w = int(x.shape[-1] * scale)
        mode = 'bicubic' if x.shape[1] == 3 else 'bilinear'
        align = False if mode == 'bicubic' else None
        x = F.interpolate(x, size=(h, w), mode=mode, align_corners=align)
    mode = 'bicubic' if x.shape[1] == 3 else 'bilinear'
    align = False if mode == 'bicubic' else None
    return F.interpolate(x, size=size, mode=mode, align_corners=align)


def _inverse_flip_logits(logits: torch.Tensor, hflip: bool, vflip: bool) -> torch.Tensor:
    out = logits
    if hflip:
        out = _flip_tensor(out, -1)
    if vflip:
        out = _flip_tensor(out, -2)
    return out


@torch.no_grad()
def predict_sync_d4(
    model: torch.nn.Module,
    img: torch.Tensor,
    ndsm: Optional[torch.Tensor] = None,
    scales: Optional[List[float]] = None,
    size: Tuple[int, int] = (1024, 1024),
) -> torch.Tensor:
    """Apply d4-like TTA (hflip, vflip, multiscale) with identical ops on ndsm."""
    scales = scales or [0.75, 1.0, 1.25, 1.5]
    model.eval()
    acc = None
    n = 0
    flips = [(False, False), (True, False), (False, True), (True, True)]
    for hflip, vflip in flips:
        for scale in scales:
            img_aug = _scale_resize(img, scale, size)
            if hflip:
                img_aug = _flip_tensor(img_aug, -1)
            if vflip:
                img_aug = _flip_tensor(img_aug, -2)
            if ndsm is not None:
                ndsm_aug = _scale_resize(ndsm, scale, size)
                if hflip:
                    ndsm_aug = _flip_tensor(ndsm_aug, -1)
                if vflip:
                    ndsm_aug = _flip_tensor(ndsm_aug, -2)
                logits = model(img_aug, ndsm=ndsm_aug)
            else:
                logits = model(img_aug)
            if isinstance(logits, tuple):
                logits = logits[0]
            logits = _inverse_flip_logits(logits, hflip, vflip)
            acc = logits if acc is None else acc + logits
            n += 1
    return acc / float(n)


class DualModalTTAModule(torch.nn.Module):
    """Lightning module wrapper exposing (img, ndsm) forward for manual TTA."""

    def __init__(self, lightning_module):
        super().__init__()
        self.lm = lightning_module

    def forward(self, img, ndsm=None):
        return self.lm(img, ndsm=ndsm)
