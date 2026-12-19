"""Potsdam dataset with optional synchronized nDSM patches."""
from __future__ import annotations

import json
import os
import os.path as osp
import random
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import albumentations as albu
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transform import Compose, RandomScale, SmartCropV1

CLASSES = ('ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter')
PALETTE = [[255, 255, 255], [0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 204, 0], [255, 0, 0]]

ORIGIN_IMG_SIZE = (1024, 1024)
INPUT_IMG_SIZE = (1024, 1024)
TEST_IMG_SIZE = (1024, 1024)

PATCH_RE = re.compile(r'^top_potsdam_(?P<tile>\d+_\d+)_(?P<row>\d+)_(?P<col>\d+)$')
TILE_RE = re.compile(r'(\d+_\d+)')
POTSDAM_TILE_SIZE = 6000


def extract_potsdam_tile(img_id: str) -> str:
    m = PATCH_RE.match(img_id)
    if m:
        return m.group('tile')
    m2 = TILE_RE.search(img_id)
    return m2.group(1) if m2 else img_id


def parse_patch_coords(img_id: str) -> Tuple[str, int, int]:
    m = PATCH_RE.match(img_id)
    if not m:
        raise ValueError(f'Cannot parse patch coords from {img_id}')
    return m.group('tile'), int(m.group('row')), int(m.group('col'))


def ndsm_tile_filename(tile: str, prefer: str = 'ownapproach') -> str:
    a, b = tile.split('_')
    suffix = 'normalized_ownapproach' if prefer == 'ownapproach' else 'normalized_lastools'
    return f'dsm_potsdam_{int(a):02d}_{int(b):02d}_{suffix}.jpg'


def get_training_transform():
    return albu.Compose([albu.Normalize()])


def train_aug(img, mask, ndsm=None):
    crop_aug = Compose([
        RandomScale(scale_list=[0.75, 1.0, 1.25, 1.5], mode='value'),
        SmartCropV1(crop_size=768, max_ratio=0.75, ignore_index=len(CLASSES), nopad=False),
    ])
    img, mask, ndsm = crop_aug(img, mask, ndsm)
    img, mask = np.array(img), np.array(mask)
    ndsm_arr = np.array(ndsm) if ndsm is not None else None
    if ndsm_arr is not None and ndsm_arr.ndim == 3:
        ndsm_arr = ndsm_arr[..., 0]
    aug = get_training_transform()(image=img.copy(), mask=mask.copy())
    img, mask = aug['image'], aug['mask']
    return img, mask, ndsm_arr


def get_val_transform():
    return albu.Compose([albu.Normalize()])


def val_aug(img, mask, ndsm=None):
    img, mask = np.array(img), np.array(mask)
    ndsm_arr = np.array(ndsm) if ndsm is not None else None
    if ndsm_arr is not None and ndsm_arr.ndim == 3:
        ndsm_arr = ndsm_arr[..., 0]
    aug = get_val_transform()(image=img.copy(), mask=mask.copy())
    img, mask = aug['image'], aug['mask']
    return img, mask, ndsm_arr


class PotsdamDataset(Dataset):
    def __init__(
        self,
        data_root='data/potsdam/test',
        mode='val',
        img_dir='images_1024',
        mask_dir='masks_1024',
        ndsm_dir: Optional[str] = None,
        ndsm_tile_root: Optional[str] = None,
        ndsm_stats_path: Optional[str] = None,
        img_suffix='.tif',
        mask_suffix='.png',
        ndsm_suffix='.tif',
        transform: Callable = val_aug,
        mosaic_ratio=0.0,
        img_size=ORIGIN_IMG_SIZE,
        tile_filter: Optional[Sequence[str]] = None,
        patch_size: int = 1024,
        ndsm_dropout_prob: float = 0.0,
        ndsm_noise_std: float = 0.0,
        ndsm_shift_px: int = 0,
        ndsm_shuffle: bool = False,
    ):
        self.data_root = data_root
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.ndsm_dir = ndsm_dir
        self.ndsm_tile_root = ndsm_tile_root
        self.img_suffix = img_suffix
        self.mask_suffix = mask_suffix
        self.ndsm_suffix = ndsm_suffix
        self.transform = transform
        self.mode = mode
        self.mosaic_ratio = mosaic_ratio
        self.img_size = img_size
        self.patch_size = patch_size
        self.ndsm_dropout_prob = ndsm_dropout_prob
        self.ndsm_noise_std = ndsm_noise_std
        self.ndsm_shift_px = ndsm_shift_px
        self.ndsm_shuffle = ndsm_shuffle
        self.tile_filter = set(tile_filter) if tile_filter else None
        self.ndsm_stats = self._load_stats(ndsm_stats_path)
        self._tile_cache: Dict[str, np.ndarray] = {}
        self.img_ids = self.get_img_ids(self.data_root, self.img_dir, self.mask_dir)

    @staticmethod
    def _load_stats(path: Optional[str]) -> Dict[str, float]:
        if not path or not osp.isfile(path):
            return {'mean': 0.0, 'std': 1.0, 'p01': 0.0, 'p99': 1.0}
        with open(path) as f:
            stats = json.load(f)
        return stats

    def __getitem__(self, index):
        p_ratio = random.random()
        if p_ratio > self.mosaic_ratio or self.mode in ('val', 'test'):
            img, mask, ndsm = self.load_img_mask_ndsm(index)
            if self.transform:
                out = self.transform(img, mask, ndsm)
                if len(out) == 3:
                    img, mask, ndsm = out
                else:
                    img, mask = out
                    ndsm = None
        else:
            img, mask, ndsm = self.load_mosaic_img_mask_ndsm(index)
            if self.transform:
                out = self.transform(img, mask, ndsm)
                if len(out) == 3:
                    img, mask, ndsm = out
                else:
                    img, mask = out
                    ndsm = None

        img = torch.from_numpy(img).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).long()
        results = dict(img_id=self.img_ids[index], img=img, gt_semantic_seg=mask)
        if ndsm is not None:
            ndsm = self._augment_ndsm(ndsm, index)
            ndsm = self._normalize_ndsm(ndsm)
            results['ndsm'] = torch.from_numpy(ndsm).unsqueeze(0).float()
        return results

    def __len__(self):
        return len(self.img_ids)

    def get_img_ids(self, data_root, img_dir, mask_dir):
        img_filename_list = sorted(os.listdir(osp.join(data_root, img_dir)))
        mask_filename_list = sorted(os.listdir(osp.join(data_root, mask_dir)))
        assert len(img_filename_list) == len(mask_filename_list)
        img_ids = [osp.splitext(name)[0] for name in mask_filename_list]
        if self.tile_filter is not None:
            img_ids = [i for i in img_ids if extract_potsdam_tile(i) in self.tile_filter]
        return img_ids

    def _normalize_ndsm(self, ndsm: np.ndarray) -> np.ndarray:
        p01 = self.ndsm_stats.get('p01', 0.0)
        p99 = self.ndsm_stats.get('p99', 1.0)
        ndsm = ndsm.astype(np.float32)
        ndsm = (ndsm - p01) / max(p99 - p01, 1e-6)
        return np.clip(ndsm, 0.0, 1.0)

    def _augment_ndsm(self, ndsm: np.ndarray, index: int) -> np.ndarray:
        if self.mode != 'train':
            return np.asarray(ndsm, dtype=np.float32)
        ndsm = np.asarray(ndsm, dtype=np.float32)
        if self.ndsm_shuffle and random.random() < 0.5:
            alt = random.randint(0, len(self.img_ids) - 1)
            _, _, alt_ndsm = self.load_img_mask_ndsm(alt)
            if alt_ndsm is not None:
                ndsm = np.asarray(alt_ndsm, dtype=np.float32)
        if self.ndsm_dropout_prob > 0 and random.random() < self.ndsm_dropout_prob:
            ndsm = np.zeros_like(ndsm, dtype=np.float32)
        if self.ndsm_noise_std > 0:
            ndsm = ndsm + np.random.normal(0, self.ndsm_noise_std, ndsm.shape).astype(np.float32)
        if self.ndsm_shift_px > 0:
            px = random.randint(-self.ndsm_shift_px, self.ndsm_shift_px)
            py = random.randint(-self.ndsm_shift_px, self.ndsm_shift_px)
            ndsm = np.roll(ndsm, shift=(py, px), axis=(0, 1))
        return ndsm


    def load_img_and_mask(self, index):
        img, mask, _ = self.load_img_mask_ndsm(index)
        return img, mask

    def load_img_mask_ndsm(self, index):
        img_id = self.img_ids[index]
        img_name = osp.join(self.data_root, self.img_dir, img_id + self.img_suffix)
        mask_name = osp.join(self.data_root, self.mask_dir, img_id + self.mask_suffix)
        img = Image.open(img_name).convert('RGB')
        mask = Image.open(mask_name).convert('L')
        ndsm = self._load_ndsm_for_patch(img_id, img.size)
        return img, mask, ndsm

    def _load_ndsm_for_patch(self, img_id: str, patch_size: Tuple[int, int]) -> Optional[Image.Image]:
        width, height = patch_size
        if self.ndsm_dir:
            ndsm_path = osp.join(self.data_root, self.ndsm_dir, img_id + self.ndsm_suffix)
            if osp.isfile(ndsm_path):
                arr = cv2.imread(ndsm_path, cv2.IMREAD_UNCHANGED)
                if arr is None:
                    return None
                if arr.ndim == 3:
                    arr = arr[..., 0]
                return Image.fromarray(arr.astype(np.float32))
        if self.ndsm_tile_root:
            tile, row, col = parse_patch_coords(img_id)
            tile_arr = self._load_tile_ndsm(tile)
            if tile_arr is None:
                return Image.fromarray(np.zeros((height, width), dtype=np.float32))
            y0 = row * self.patch_size
            x0 = col * self.patch_size
            crop = tile_arr[y0:y0 + height, x0:x0 + width]
            if crop.size == 0:
                crop = np.zeros((height, width), dtype=np.float32)
            elif crop.shape[0] != height or crop.shape[1] != width:
                crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)
            return Image.fromarray(crop.astype(np.float32))
        return None

    def _load_tile_ndsm(self, tile: str) -> Optional[np.ndarray]:
        if tile in self._tile_cache:
            return self._tile_cache[tile]
        if not self.ndsm_tile_root:
            return None
        for prefer in ('ownapproach', 'lastools'):
            fname = ndsm_tile_filename(tile, prefer=prefer)
            path = osp.join(self.ndsm_tile_root, fname)
            if osp.isfile(path):
                arr = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if arr is not None:
                    if arr.shape != (POTSDAM_TILE_SIZE, POTSDAM_TILE_SIZE):
                        arr = cv2.resize(
                            arr, (POTSDAM_TILE_SIZE, POTSDAM_TILE_SIZE),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    self._tile_cache[tile] = arr.astype(np.float32)
                    return self._tile_cache[tile]
        return None

    def load_mosaic_img_mask_ndsm(self, index):
        indexes = [index] + [random.randint(0, len(self.img_ids) - 1) for _ in range(3)]
        imgs, masks, ndsms = [], [], []
        for idx in indexes:
            img, mask, ndsm = self.load_img_mask_ndsm(idx)
            imgs.append(np.array(img))
            masks.append(np.array(mask))
            ndsms.append(np.array(ndsm) if ndsm is not None else None)

        w = self.img_size[1]
        h = self.img_size[0]
        offset_x = random.randint(w // 4, w - w // 4)
        offset_y = random.randint(h // 4, h - h // 4)

        def crop_pair(a, b, c, cw, ch):
            crop = albu.RandomCrop(width=cw, height=ch)
            if c is None:
                out = crop(image=a.copy(), mask=b.copy())
                return out['image'], out['mask'], None
            out = crop(image=a.copy(), mask=b.copy())
            c_crop = np.array(Image.fromarray(a).crop((0, 0, cw, ch)))  # fallback unused
            c_out = albu.RandomCrop(width=cw, height=ch)(image=c.copy())['image']
            return out['image'], out['mask'], c_out

        crop_a = albu.RandomCrop(width=offset_x, height=offset_y)(image=imgs[0], mask=masks[0])
        crop_b = albu.RandomCrop(width=w - offset_x, height=offset_y)(image=imgs[1], mask=masks[1])
        crop_c = albu.RandomCrop(width=offset_x, height=h - offset_y)(image=imgs[2], mask=masks[2])
        crop_d = albu.RandomCrop(width=w - offset_x, height=h - offset_y)(image=imgs[3], mask=masks[3])

        img = np.concatenate((np.concatenate((crop_a['image'], crop_b['image']), axis=1),
                              np.concatenate((crop_c['image'], crop_d['image']), axis=1)), axis=0)
        mask = np.concatenate((np.concatenate((crop_a['mask'], crop_b['mask']), axis=1),
                               np.concatenate((crop_c['mask'], crop_d['mask']), axis=1)), axis=0)
        if all(n is not None for n in ndsms):
            n_a = albu.RandomCrop(width=offset_x, height=offset_y)(image=ndsms[0])['image']
            n_b = albu.RandomCrop(width=w - offset_x, height=offset_y)(image=ndsms[1])['image']
            n_c = albu.RandomCrop(width=offset_x, height=h - offset_y)(image=ndsms[2])['image']
            n_d = albu.RandomCrop(width=w - offset_x, height=h - offset_y)(image=ndsms[3])['image']
            ndsm = np.concatenate((np.concatenate((n_a, n_b), axis=1),
                                   np.concatenate((n_c, n_d), axis=1)), axis=0)
        else:
            ndsm = None
        return Image.fromarray(img), Image.fromarray(mask), Image.fromarray(ndsm) if ndsm is not None else None
