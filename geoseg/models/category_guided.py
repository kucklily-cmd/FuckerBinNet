"""Category-guided window context from CIGFormer (Remote Sensing, 2025).

The global branch of CIGTM uses the coarse class scores as queries and keys,
so pixels with similar class distributions share features inside a window and
across windows. The two output projections are zero-initialized.
"""
import torch
from torch import nn
import torch.nn.functional as F


class CategoryGuidedGather(nn.Module):
    def __init__(self, channels, num_classes, window=8):
        super().__init__()
        self.window = window
        self.coarse = nn.Conv2d(channels, num_classes, kernel_size=1)
        self.local_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.global_proj = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.local_proj.weight)
        nn.init.zeros_(self.local_proj.bias)
        nn.init.zeros_(self.global_proj.weight)
        nn.init.zeros_(self.global_proj.bias)

    def forward(self, feat):
        scores = self.coarse(feat).softmax(dim=1)
        local = self._within_windows(feat, scores)
        cross = self._across_windows(feat, scores)
        return self.local_proj(local) + self.global_proj(cross)

    def _pad(self, feat, scores):
        height, width = feat.shape[-2:]
        window = self.window
        pad_h = (window - height % window) % window
        pad_w = (window - width % window) % window
        if pad_h or pad_w:
            feat = F.pad(feat, (0, pad_w, 0, pad_h))
            scores = F.pad(scores, (0, pad_w, 0, pad_h))
        return feat, scores, height, width

    def _within_windows(self, feat, scores):
        feat, scores, height, width = self._pad(feat, scores)
        window = self.window
        batch, channels, padded_h, padded_w = feat.shape
        classes = scores.shape[1]
        grid_h, grid_w = padded_h // window, padded_w // window

        def tokens(tensor, count):
            tensor = tensor.reshape(batch, count, grid_h, window, grid_w, window)
            tensor = tensor.permute(0, 2, 4, 3, 5, 1)
            return tensor.reshape(batch * grid_h * grid_w, window * window, count)

        query = tokens(scores, classes)
        value = tokens(feat, channels)
        attn = torch.matmul(query, query.transpose(-1, -2)) / (classes ** 0.5)
        mixed = torch.matmul(attn.softmax(dim=-1), value)
        mixed = mixed.reshape(batch, grid_h, grid_w, window, window, channels)
        mixed = mixed.permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, padded_h, padded_w)
        return mixed[:, :, :height, :width]

    def _across_windows(self, feat, scores):
        feat, scores, height, width = self._pad(feat, scores)
        window = self.window
        batch, channels, padded_h, padded_w = feat.shape
        classes = scores.shape[1]
        value = F.avg_pool2d(feat, window, stride=window)
        query = F.avg_pool2d(scores, window, stride=window)
        tokens_v = value.flatten(2).transpose(1, 2)
        tokens_q = query.flatten(2).transpose(1, 2)
        attn = torch.matmul(tokens_q, tokens_q.transpose(-1, -2)) / (classes ** 0.5)
        mixed = torch.matmul(attn.softmax(dim=-1), tokens_v)
        grid_h, grid_w = padded_h // window, padded_w // window
        mixed = mixed.transpose(1, 2).reshape(batch, channels, grid_h, grid_w)
        mixed = mixed.repeat_interleave(window, dim=2).repeat_interleave(window, dim=3)
        return mixed[:, :, :height, :width]
