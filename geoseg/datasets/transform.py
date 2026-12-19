"""GeoSeg transforms with optional synchronized nDSM augmentation."""
import numbers
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, mask, ndsm=None):
        assert img.size == mask.size
        for t in self.transforms:
            img, mask, ndsm = t(img, mask, ndsm)
        return img, mask, ndsm


class RandomCrop(object):
    def __init__(self, size=512, ignore_index=12, nopad=True):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size
        self.ignore_index = ignore_index
        self.nopad = nopad
        self.pad_color = (0, 0, 0)
        self.ndsm_pad = 0.0

    def __call__(self, img, mask, ndsm=None, centroid=None):
        assert img.size == mask.size
        w, h = img.size
        th, tw = self.size
        if w == tw and h == th:
            return img, mask, ndsm

        if self.nopad:
            if th > h or tw > w:
                shorter_side = min(w, h)
                th, tw = shorter_side, shorter_side
        else:
            pad_h = (th - h) // 2 + 1 if th > h else 0
            pad_w = (tw - w) // 2 + 1 if tw > w else 0
            border = (pad_w, pad_h, pad_w, pad_h)
            if pad_h or pad_w:
                img = ImageOps.expand(img, border=border, fill=self.pad_color)
                mask = ImageOps.expand(mask, border=border, fill=self.ignore_index)
                if ndsm is not None:
                    ndsm = ImageOps.expand(ndsm, border=border, fill=self.ndsm_pad)
                w, h = img.size

        if centroid is not None:
            c_x, c_y = centroid
            max_x = w - tw
            max_y = h - th
            x1 = min(max_x, max(0, random.randint(c_x - tw, c_x)))
            y1 = min(max_y, max(0, random.randint(c_y - th, c_y)))
        else:
            x1 = 0 if w == tw else random.randint(0, w - tw)
            y1 = 0 if h == th else random.randint(0, h - th)

        box = (x1, y1, x1 + tw, y1 + th)
        img = img.crop(box)
        mask = mask.crop(box)
        if ndsm is not None:
            ndsm = ndsm.crop(box)
        return img, mask, ndsm


class RandomScale(object):
    def __init__(self, scale_list=(0.75, 1.0, 1.25), mode='value'):
        self.scale_list = scale_list
        self.mode = mode

    def __call__(self, img, mask, ndsm=None):
        oh, ow = img.size
        if self.mode == 'value':
            scale_amt = float(np.random.choice(self.scale_list))
        else:
            scale_amt = random.uniform(self.scale_list[0], self.scale_list[-1])
        h = int(scale_amt * oh)
        w = int(scale_amt * ow)
        img = img.resize((w, h), Image.BICUBIC)
        mask = mask.resize((w, h), Image.NEAREST)
        if ndsm is not None:
            ndsm = ndsm.resize((w, h), Image.BILINEAR)
        return img, mask, ndsm


class SmartCropV1(object):
    def __init__(self, crop_size=512, max_ratio=0.75, ignore_index=12, nopad=False):
        self.crop_size = crop_size
        self.max_ratio = max_ratio
        self.ignore_index = ignore_index
        self.crop = RandomCrop(crop_size, ignore_index=ignore_index, nopad=nopad)

    def __call__(self, img, mask, ndsm=None):
        assert img.size == mask.size
        count = 0
        while True:
            img_crop, mask_crop, ndsm_crop = self.crop(img.copy(), mask.copy(), ndsm.copy() if ndsm is not None else None)
            count += 1
            labels, cnt = np.unique(np.array(mask_crop), return_counts=True)
            cnt = cnt[labels != self.ignore_index]
            if len(cnt) > 1 and np.max(cnt) / np.sum(cnt) < self.max_ratio:
                break
            if count > 10:
                break
        return img_crop, mask_crop, ndsm_crop


class RandomHorizontalFlip(object):
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, img, mask=None, ndsm=None):
        if random.random() < self.prob:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if mask is not None:
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if ndsm is not None:
                ndsm = ndsm.transpose(Image.FLIP_LEFT_RIGHT)
        return img, mask, ndsm


class RandomVerticalFlip(object):
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, img, mask=None, ndsm=None):
        if random.random() < self.prob:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            if mask is not None:
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
            if ndsm is not None:
                ndsm = ndsm.transpose(Image.FLIP_TOP_BOTTOM)
        return img, mask, ndsm
