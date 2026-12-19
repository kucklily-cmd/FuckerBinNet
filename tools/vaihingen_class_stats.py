"""Scan Vaihingen train masks and compute per-area class pixel counts."""
import argparse
import json
import os
import os.path as osp
import re

import numpy as np
from PIL import Image
from tqdm import tqdm

CLASSES = ('ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter')


def extract_tile_prefix(img_id: str) -> str:
    """top_mosaic_09cm_area10_0_0 -> top_mosaic_09cm_area10"""
    m = re.match(r'^(top_mosaic_09cm_area\d+)', img_id)
    if m:
        return m.group(1)
    parts = img_id.split('_')
    for i, p in enumerate(parts):
        if p.startswith('area'):
            return '_'.join(parts[: i + 1])
    return img_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='data/vaihingen/train')
    parser.add_argument('--mask-dir', default='masks_1024')
    parser.add_argument('--output', default='experiments/class_stats_by_area.json')
    args = parser.parse_args()

    mask_root = osp.join(args.data_root, args.mask_dir)
    files = sorted([f for f in os.listdir(mask_root) if f.endswith('.png')])
    area_stats = {}

    for fname in tqdm(files, desc='scan masks'):
        img_id = osp.splitext(fname)[0]
        tile = extract_tile_prefix(img_id)
        mask = np.array(Image.open(osp.join(mask_root, fname)).convert('L'))
        if tile not in area_stats:
            area_stats[tile] = {c: 0 for c in CLASSES}
            area_stats[tile]['total_pixels'] = 0
            area_stats[tile]['num_patches'] = 0
        area_stats[tile]['num_patches'] += 1
        area_stats[tile]['total_pixels'] += int(mask.size)
        for ci, cname in enumerate(CLASSES):
            area_stats[tile][cname] += int((mask == ci).sum())

    os.makedirs(osp.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(area_stats, f, indent=2)

    print(f'Wrote {len(area_stats)} areas -> {args.output}')
    for tile, st in sorted(area_stats.items()):
        car = st['Car']
        print(f"  {tile}: patches={st['num_patches']}, Car={car}")


if __name__ == '__main__':
    main()
