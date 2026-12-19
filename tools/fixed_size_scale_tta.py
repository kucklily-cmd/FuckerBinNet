"""Multiscale TTA for fixed-input encoders (e.g. Swin img_size=1024)."""
from typing import List, Optional, Tuple, Union

from ttach import functional as F
from ttach.base import DualTransform


class ScaleThenResize(DualTransform):
    """Scale image by factor, then resize to a fixed spatial size for inference."""

    identity_param = 1

    def __init__(
        self,
        scales: List[Union[int, float]],
        size: Tuple[int, int] = (1024, 1024),
        interpolation: str = 'bicubic',
        align_corners: Optional[bool] = False,
    ):
        if self.identity_param not in scales:
            scales = [self.identity_param] + list(scales)
        self.size = size
        self.interpolation = interpolation
        self.align_corners = align_corners
        super().__init__('scale', scales)

    def apply_aug_image(self, image, scale=1, **kwargs):
        if scale != self.identity_param:
            image = F.scale(
                image,
                scale,
                interpolation=self.interpolation,
                align_corners=self.align_corners,
            )
        return F.resize(
            image,
            self.size,
            interpolation=self.interpolation,
            align_corners=self.align_corners,
        )

    def apply_deaug_mask(self, mask, scale=1, **kwargs):
        return mask

    def apply_deaug_label(self, label, scale=1, **kwargs):
        return label

    def apply_deaug_keypoints(self, keypoints, scale=1, **kwargs):
        return keypoints
