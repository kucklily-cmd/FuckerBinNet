"""Generate train/val area split manifests with Car-class balance."""
import argparse
import json
import os
import os.path as osp
import random
import re

CLASSES = ('ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter')


def extract_tile_prefix(img_id: str) -> str:
    m = re.match(r'^(top_mosaic_09cm_area\d+)', img_id)
    if m:
        return m.group(1)
    parts = img_id.split('_')
    for i, p in enumerate(parts):
        if p.startswith('area'):
            return '_'.join(parts[: i + 1])
    return img_id


def car_score(area_stats, tile):
    return area_stats[tile].get('Car', 0)


def generate_one_split(all_tiles, area_stats, val_n, rng, min_val_car=50000):
    """Pick val_n areas; ensure val has sufficient Car pixels."""
    tiles_with_car = [t for t in all_tiles if car_score(area_stats, t) > 0]
    tiles_no_car = [t for t in all_tiles if car_score(area_stats, t) == 0]

    best = None
    best_score = -1
    for _ in range(200):
        if len(tiles_with_car) >= 1 and val_n >= 2:
            n_car_val = min(max(1, val_n // 2), len(tiles_with_car))
            n_other = val_n - n_car_val
            val_car = rng.sample(tiles_with_car, n_car_val)
            pool_other = [t for t in all_tiles if t not in val_car]
            if n_other > len(pool_other):
                continue
            val_other = rng.sample(pool_other, n_other) if n_other else []
            val_areas = val_car + val_other
        else:
            val_areas = rng.sample(all_tiles, min(val_n, len(all_tiles)))

        val_car_px = sum(car_score(area_stats, t) for t in val_areas)
        if val_car_px < min_val_car and tiles_with_car:
            continue
        train_areas = [t for t in all_tiles if t not in val_areas]
        if len(train_areas) < 10:
            continue
        score = val_car_px + len(val_areas) * 1000
        if score > best_score:
            best_score = score
            best = (train_areas, val_areas, val_car_px)

    if best is None:
        val_areas = rng.sample(all_tiles, min(val_n, len(all_tiles)))
        train_areas = [t for t in all_tiles if t not in val_areas]
        val_car_px = sum(car_score(area_stats, t) for t in val_areas)
        best = (train_areas, val_areas, val_car_px)

    train_areas, val_areas, val_car_px = best
    return {
        'train_areas': sorted(train_areas),
        'val_areas': sorted(val_areas),
        'car_pixels_val': val_car_px,
        'val_area_count': len(val_areas),
        'train_area_count': len(train_areas),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stats', default='experiments/class_stats_by_area.json')
    parser.add_argument('--output-dir', default='experiments/splits')
    parser.add_argument('--num-splits', type=int, default=20)
    parser.add_argument('--val-areas', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    with open(args.stats) as f:
        area_stats = json.load(f)

    all_tiles = sorted(area_stats.keys())
    # drop anomalous partial tile names if any
    all_tiles = [t for t in all_tiles if t.count('_') >= 3 or 'area' in t]

    os.makedirs(args.output_dir, exist_ok=True)
    rng = random.Random(args.seed)

    for i in range(1, args.num_splits + 1):
        split_rng = random.Random(args.seed + i * 997)
        manifest = generate_one_split(all_tiles, area_stats, args.val_areas, split_rng)
        manifest['split_id'] = f'split_{i:02d}'
        manifest['seed'] = args.seed + i * 997
        out_path = osp.join(args.output_dir, f'split_{i:02d}.json')
        with open(out_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        print(f'{manifest["split_id"]}: val={manifest["val_areas"]}, car_val={manifest["car_pixels_val"]}')


if __name__ == '__main__':
    main()
