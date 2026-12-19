"""Full-resolution class decision conditioned on the frozen H/4 fusion."""
import torch
from torch import nn
import torch.nn.functional as F


class _ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=False),
        )


class FullResDecision(nn.Module):
    """Three stride-1 3x3 layers classify at the input resolution.

    The original image supplies the spatial evidence. The fused H/4 map is
    bilinearly upsampled and concatenated as a condition; it is not the grid
    on which the class is decided. The final 1x1 is zero-initialized, so the
    logit correction is exactly zero at step 0.
    """

    def __init__(self, feat_channels, num_classes, hidden=64):
        super().__init__()
        self.mix = nn.Sequential(
            _ConvBNReLU(3 + feat_channels, hidden),
            _ConvBNReLU(hidden, hidden),
            _ConvBNReLU(hidden, hidden),
        )
        self.classifier = nn.Conv2d(hidden, num_classes, kernel_size=1)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, image, feature):
        if image.shape[-2:] == feature.shape[-2:]:
            raise ValueError("full-resolution decision expects a coarser condition feature")
        condition = F.interpolate(
            feature, size=image.shape[-2:], mode="bilinear", align_corners=False,
        )
        return self.classifier(self.mix(torch.cat([image, condition], dim=1)))
