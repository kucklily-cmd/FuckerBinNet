"""Training-only EMA class memory, read as a residual by the D0 classifier."""
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


class ClassPrototypeResidual(nn.Module):
    def __init__(self, channels, num_classes, momentum=0.7, purity=0.75, min_cells=4):
        super().__init__()
        self.momentum = momentum
        self.purity = purity
        self.min_cells = min_cells
        # Vaihingen's last class (Clutter) remains the original head's responsibility.
        self.register_buffer("prototypes", torch.zeros(num_classes - 1, channels))
        self.register_buffer("updates", torch.zeros(num_classes - 1, dtype=torch.long))
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, feature, logits):
        unit = F.normalize(feature.float(), dim=1)
        scores = torch.einsum("bchw,kc->bkhw", unit, self.prototypes)
        scores = F.interpolate(scores, size=logits.shape[-2:], mode="bilinear",
                               align_corners=False)
        delta = (self.scale.tanh() * scores).to(logits.dtype)
        return logits + F.pad(delta, (0, 0, 0, 0, 0, 1))

    @torch.no_grad()
    def update(self, feature, target):
        if not self.training:
            return
        if target.ndim != 3 or target.shape[0] != feature.shape[0]:
            raise ValueError("prototype update expects aligned BxHxW training targets")
        n = self.prototypes.size(0)
        size = feature.shape[-2:]
        classes = torch.arange(n, device=target.device)[None, :, None, None]
        pure = F.adaptive_avg_pool2d((target[:, None] == classes).float(), size)
        valid = F.adaptive_max_pool2d(((target < 0) | (target > n))[:, None].float(), size)
        chosen = (pure >= self.purity) & (valid == 0)
        with torch.autocast(device_type=feature.device.type, enabled=False):
            embeddings = F.normalize(feature.detach().float(), dim=1)
            sums = torch.einsum("bkhw,bchw->kc", chosen.float(), embeddings)
            counts = chosen.sum(dim=(0, 2, 3))
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(sums)
                dist.all_reduce(counts)
            available = (counts >= self.min_cells) & (sums.norm(dim=1) > 1e-8)
            means = F.normalize(sums, dim=1)
            ema = F.normalize(self.momentum * self.prototypes
                              + (1 - self.momentum) * means, dim=1)
            new = torch.where(self.updates[:, None] > 0, ema, means)
            self.prototypes.copy_(torch.where(available[:, None], new, self.prototypes))
            self.updates.add_(available)
