#!/usr/bin/env python3
"""Prepare tile-level nDSM JPG tiles and train-set normalization stats."""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import zipfile

import cv2
import numpy as np
from tqdm import tqdm

from geoseg.datasets.potsdam_dataset import extract_potsdam_tile, ndsm_tile_filename


def extract_ndsm_zip(zip_path: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        for name in zf.namelist():
            if name.endswith('.jpg') and 'normalized' in name:
                base = osp.basename(name)
                target = osp.join(out_dir, base)
                if not osp.isfile(target):
                    with zf.open(name) as src, open(target, 'wb') as dst:
                        dst.write(src.read())


def compute_train_stats(data_root: str, train_tiles, out_path: str, ndsm_tile_root: str) -> dict:
    tiles = sorted(set(train_tiles or []))
    if not tiles:
        img_dir = osp.join(data_root, 'train', 'images_1024')
        tiles = sorted({extract_potsdam_tile(osp.splitext(f)[0]) for f in os.listdir(img_dir) if f.endswith('.tif')})
    values = []
    for tile in tqdm(tiles, desc='ndsm-stats'):
        path = osp.join(ndsm_tile_root, ndsm_tile_filename(tile))
        if not osp.isfile(path):
            path = osp.join(ndsm_tile_root, ndsm_tile_filename(tile, prefer='lastools'))
        if not osp.isfile(path):
            continue
        arr = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if arr is None:
            continue
        values.append(arr.astype(np.float32).ravel())
    if not values:
        raise RuntimeError('No nDSM tiles found for stats computation')
    allv = np.concatenate(values)
    stats = {
        'mean': float(allv.mean()),
        'std': float(allv.std()),
        'p01': float(np.percentile(allv, 1)),
        'p99': float(np.percentile(allv, 99)),
        'count_pixels': int(allv.size),
    }
    os.makedirs(osp.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(stats, f, indent=2)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip-path', default='/home/sy/datasets/potsdam/1_DSM_normalisation.zip')
    parser.add_argument('--ndsm-tile-root', default='/home/sy/datasets/potsdam/1_DSM_normalisation')
    parser.add_argument('--data-root', default='data/potsdam')
    parser.add_argument('--stats-out', default='experiments/potsdam/ndsm_train_stats.json')
    parser.add_argument('--split-json', default='experiments/potsdam/split_11.json')
    args = parser.parse_args()

    os.makedirs(args.ndsm_tile_root, exist_ok=True)
    if osp.isfile(args.zip_path) and not os.listdir(args.ndsm_tile_root):
        extract_ndsm_zip(args.zip_path, args.ndsm_tile_root)

    train_tiles = None
    if osp.isfile(args.split_json):
        with open(args.split_json) as f:
            split = json.load(f)
        train_tiles = set(split.get('train_tiles', []))

    stats = compute_train_stats(args.data_root, train_tiles, args.stats_out, args.ndsm_tile_root)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
