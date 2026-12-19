#!/usr/bin/env python3
"""Per-tile class pixel stats for Potsdam train patches."""
import argparse
import json
import os
import os.path as osp
from collections import defaultdict

import numpy as np
from PIL import Image
from tqdm import tqdm

import sys
sys.path.insert(0, osp.abspath(osp.join(osp.dirname(__file__), '../..')))
from geoseg.datasets.potsdam_dataset import CLASSES, extract_potsdam_tile

GEOSEG_ROOT = osp.abspath(osp.join(osp.dirname(__file__), '../..'))
DEFAULT_TRAIN = osp.join(GEOSEG_ROOT, 'data/potsdam/train/masks_1024')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mask-dir', default=DEFAULT_TRAIN)
    parser.add_argument('--output', default=osp.join(GEOSEG_ROOT, 'experiments/potsdam/class_stats_by_tile.json'))
    args = parser.parse_args()

    stats = defaultdict(lambda: defaultdict(int))
    files = sorted(f for f in os.listdir(args.mask_dir) if f.endswith('.png'))
    for fname in tqdm(files, desc='stats'):
        tile = extract_potsdam_tile(osp.splitext(fname)[0])
        mask = np.array(Image.open(osp.join(args.mask_dir, fname)))
        for c in range(len(CLASSES)):
            stats[tile][CLASSES[c]] += int((mask == c).sum())

    out = {tile: dict(counts) for tile, counts in sorted(stats.items())}
    os.makedirs(osp.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'wrote {args.output} ({len(out)} tiles)')


if __name__ == '__main__':
    main()
