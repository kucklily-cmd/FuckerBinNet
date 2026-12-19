#!/usr/bin/env python3
"""Generate Potsdam train-tile val holdout manifests."""
import argparse
import json
import os
import os.path as osp
import random

GEOSEG_ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
DEFAULT_STATS = osp.join(GEOSEG_ROOT, 'experiments/potsdam/class_stats_by_tile.json')

ALL_TRAIN_TILES = [
    '2_10', '2_11', '2_12', '3_10', '3_11', '3_12', '4_10', '4_11', '4_12',
    '5_10', '5_11', '5_12', '6_10', '6_11', '6_12', '6_7', '6_8', '6_9',
    '7_10', '7_11', '7_12', '7_7', '7_8', '7_9',
]


def car_score(tile_stats, tile):
    return tile_stats.get(tile, {}).get('Car', 0)


def clutter_score(tile_stats, tile):
    return tile_stats.get(tile, {}).get('Clutter', 0)


def generate_one_split(all_tiles, tile_stats, val_n, rng, min_val_car=50000):
    best = None
    best_score = -1
    for _ in range(200):
        val_tiles = rng.sample(all_tiles, min(val_n, len(all_tiles)))
        val_car = sum(car_score(tile_stats, t) for t in val_tiles)
        if val_car < min_val_car:
            continue
        train_tiles = [t for t in all_tiles if t not in val_tiles]
        if len(train_tiles) < 10:
            continue
        val_clutter = sum(clutter_score(tile_stats, t) for t in val_tiles)
        score = val_car + val_clutter * 0.5 + len(val_tiles) * 1000
        if score > best_score:
            best_score = score
            best = (train_tiles, val_tiles, val_car, val_clutter)
    if best is None:
        val_tiles = rng.sample(all_tiles, min(val_n, len(all_tiles)))
        train_tiles = [t for t in all_tiles if t not in val_tiles]
        val_car = sum(car_score(tile_stats, t) for t in val_tiles)
        val_clutter = sum(clutter_score(tile_stats, t) for t in val_tiles)
        best = (train_tiles, val_tiles, val_car, val_clutter)
    train_tiles, val_tiles, val_car, val_clutter = best
    return {
        'train_tiles': sorted(train_tiles),
        'val_tiles': sorted(val_tiles),
        'car_pixels_val': val_car,
        'clutter_pixels_val': val_clutter,
        'val_tile_count': len(val_tiles),
        'train_tile_count': len(train_tiles),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stats', default=DEFAULT_STATS)
    parser.add_argument('--output-dir', default=osp.join(GEOSEG_ROOT, 'experiments/potsdam/splits'))
    parser.add_argument('--num-splits', type=int, default=20)
    parser.add_argument('--val-tiles', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    with open(args.stats) as f:
        tile_stats = json.load(f)
    all_tiles = [t for t in ALL_TRAIN_TILES if t in tile_stats]
    os.makedirs(args.output_dir, exist_ok=True)

    for i in range(1, args.num_splits + 1):
        split_rng = random.Random(args.seed + i * 997)
        manifest = generate_one_split(all_tiles, tile_stats, args.val_tiles, split_rng)
        manifest['split_id'] = f'split_{i:02d}'
        manifest['seed'] = args.seed + i * 997
        out_path = osp.join(args.output_dir, f'split_{i:02d}.json')
        with open(out_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        print(f'{manifest["split_id"]}: val={manifest["val_tiles"]}, car={manifest["car_pixels_val"]}')


if __name__ == '__main__':
    main()
