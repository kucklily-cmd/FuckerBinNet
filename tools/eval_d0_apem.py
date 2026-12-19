"""Vaihingen split01 diagnostics for the D0/APEM paired experiment."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from geoseg.datasets.vaihingen_dataset import extract_tile_prefix
from tools.cfg import py2cfg


def boundary_band(target, valid, radius=8):
    """Only edges between two valid GT classes seed the boundary band."""
    seeds = np.zeros_like(valid)
    horizontal = (target[:, :-1] != target[:, 1:]) & valid[:, :-1] & valid[:, 1:]
    vertical = (target[:-1] != target[1:]) & valid[:-1] & valid[1:]
    seeds[:, :-1] |= horizontal
    seeds[:, 1:] |= horizontal
    seeds[:-1] |= vertical
    seeds[1:] |= vertical
    if not seeds.any():
        return seeds
    distance = cv2.distanceTransform((~seeds).astype(np.uint8),
                                     cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return valid & (distance <= radius)


def summarize(confusion, classes):
    gt = confusion.sum(axis=1)
    pred = confusion.sum(axis=0)
    correct = confusion.diagonal()
    union = gt + pred - correct
    iou = np.divide(correct, union, out=np.full(len(classes), np.nan), where=union > 0)
    foreground = iou[:-1][np.isfinite(iou[:-1])]
    return {
        "miou5": float(foreground.mean()) if foreground.size else None,
        "iou": {k: (float(x) if np.isfinite(x) else None) for k, x in zip(classes, iou)},
        "support": dict(zip(classes, gt.tolist())),
        "confusion": confusion.tolist(),
    }


def evaluate(config, checkpoint):
    cfg = py2cfg(config)
    classes = list(cfg.classes)
    n = len(classes)
    net = cfg.net
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = {k[4:]: v for k, v in ckpt["state_dict"].items() if k.startswith("net.")}
    net.load_state_dict(state, strict=True)
    del state, ckpt
    net.cuda().eval()
    groups = {}
    with torch.inference_mode():
        for batch in cfg.val_loader:
            pred = net(batch["img"].cuda(non_blocking=True)).argmax(1).cpu().numpy()
            for name, target, estimate in zip(batch["img_id"], batch["gt_semantic_seg"].numpy(), pred):
                area = extract_tile_prefix(name)
                valid = (target >= 0) & (target < n)
                band = boundary_band(target, valid)
                for group in ("pooled", area):
                    stats = groups.setdefault(
                        group, {k: np.zeros((n, n), dtype=np.int64)
                                for k in ("all", "interior", "boundary")})
                    for key, keep in (("all", valid), ("interior", valid & ~band),
                                      ("boundary", band)):
                        encoded = n * target[keep] + estimate[keep]
                        stats[key] += np.bincount(encoded, minlength=n * n).reshape(n, n)
    if set(groups) != {"pooled", *cfg.VAL_AREAS}:
        raise RuntimeError(f"Incorrect validation areas: {list(groups)}")
    return {"checkpoint": str(checkpoint), "classes": classes, "boundary_radius_px": 8,
            "groups": {g: {k: summarize(v, classes) for k, v in group.items()}
                       for g, group in groups.items()}}


def compare(baseline, candidate):
    classes = baseline["classes"]
    if classes != candidate["classes"] or baseline["groups"].keys() != candidate["groups"].keys():
        raise ValueError("Validation protocol differs between arms")
    base, apem = baseline["groups"]["pooled"], candidate["groups"]["pooled"]
    for k in base:
        if base[k]["support"] != apem[k]["support"]:
            raise ValueError(f"Validation targets differ between arms: {k}")
    delta = {k: 100 * (apem[k]["miou5"] - base[k]["miou5"]) for k in base}
    delta_car = 100 * (apem["all"]["iou"]["Car"] - base["all"]["iou"]["Car"])
    old = np.array(base["interior"]["confusion"])
    new = np.array(apem["interior"]["confusion"])
    pairs = sorted(((int(old[i, j]), i, j) for i in range(len(classes) - 1)
                    for j in range(len(classes)) if i != j and old[i, j]), reverse=True)
    return {
        "delta_miou5_pp": delta,
        "delta_car_iou_pp": delta_car,
        "major_baseline_interior_errors": [
            {"gt": classes[i], "pred": classes[j], "d0": count, "apem": int(new[i, j])}
            for count, i, j in pairs[:5]
        ],
        "d4_confirm": delta["all"] > 0 and delta["interior"] > 0 and delta_car >= -0.5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("D0_JSON", "APEM_JSON"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.compare and not (args.config or args.checkpoint):
        result = compare(*(json.loads(p.read_text()) for p in args.compare))
    elif args.config and args.checkpoint and not args.compare:
        result = evaluate(args.config, args.checkpoint)
    else:
        parser.error("provide --compare or both --config and --checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print(json.dumps(result.get("groups", {}).get("pooled", result), indent=2))


if __name__ == "__main__":
    main()
