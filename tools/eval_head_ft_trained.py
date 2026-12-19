"""Boundary-band validation for a large-selective-kernel checkpoint."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.cfg import py2cfg

BASE_MIOU5 = {
    "all": float(os.environ.get("D0_ALL", "0.7832346507")),
    "boundary": float(os.environ.get("D0_BOUNDARY", "0.6060298383")),
}
BASE_IOU = {
    "LowVeg": float(os.environ.get("D0_LOW", "0.6223927076")),
    "Tree": float(os.environ.get("D0_TREE", "0.8090857193")),
    "Car": float(os.environ.get("D0_CAR", "0.7323270841")),
}


def boundary_band(target, valid, radius=8):
    seeds = np.zeros_like(valid)
    horizontal = (target[:, :-1] != target[:, 1:]) & valid[:, :-1] & valid[:, 1:]
    vertical = (target[:-1] != target[1:]) & valid[:-1] & valid[1:]
    seeds[:, :-1] |= horizontal
    seeds[:, 1:] |= horizontal
    seeds[:-1] |= vertical
    seeds[1:] |= vertical
    if not seeds.any():
        return seeds
    distance = cv2.distanceTransform(
        (~seeds).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE,
    )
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
        "iou": {name: (None if not np.isfinite(value) else float(value))
                for name, value in zip(classes, iou)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radius", type=int, default=8)
    args = parser.parse_args()

    cfg = py2cfg(args.config)
    head_names = [name for name, _ in cfg.net.named_parameters() if "decoder.head." in name]
    if not head_names:
        raise RuntimeError("decoder.head is required")
    classes = list(cfg.classes)
    n = len(classes)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = {key[4:]: value for key, value in ckpt["state_dict"].items() if key.startswith("net.")}
    missing, unexpected = cfg.net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"load mismatch missing={missing[:8]} unexpected={unexpected[:8]}")
    del state, ckpt
    net = cfg.net.cuda().eval()

    stats = {key: np.zeros((n, n), dtype=np.int64) for key in ("all", "interior", "boundary")}
    with torch.inference_mode():
        for batch in cfg.val_loader:
            logits = net(batch["img"].cuda(non_blocking=True))
            if isinstance(logits, tuple):
                logits = logits[0]
            pred = logits.argmax(dim=1).cpu().numpy()
            for target, estimate in zip(batch["gt_semantic_seg"].numpy(), pred):
                valid = (target >= 0) & (target < n)
                band = boundary_band(target, valid, radius=args.radius)
                for key, keep in (
                    ("all", valid),
                    ("interior", valid & ~band),
                    ("boundary", band),
                ):
                    encoded = n * target[keep] + estimate[keep]
                    stats[key] += np.bincount(encoded, minlength=n * n).reshape(n, n)

    result = {key: summarize(value, classes) for key, value in stats.items()}
    iou = result["all"]["iou"]
    band_iou = result["boundary"]["iou"]
    delta = {
        "all": 100.0 * (result["all"]["miou5"] - BASE_MIOU5["all"]),
        "boundary": 100.0 * (result["boundary"]["miou5"] - BASE_MIOU5["boundary"]),
        "LowVeg": 100.0 * (iou["LowVeg"] - BASE_IOU["LowVeg"]),
        "Tree": 100.0 * (iou["Tree"] - BASE_IOU["Tree"]),
        "Car": 100.0 * (iou["Car"] - BASE_IOU["Car"]),
    }
    if os.environ.get("D0_INTERIOR"):
        delta["interior"] = 100.0 * (result["interior"]["miou5"] - float(os.environ["D0_INTERIOR"]))
    result["delta_vs_base_pp"] = delta
    result["decision"] = {
        "lowveg_up": delta["LowVeg"] > 0,
        "tree_up": delta["Tree"] > 0,
        "boundary_up": delta["boundary"] > 0,
    }
    result["decision"]["val_pattern"] = all(result["decision"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "delta_vs_base_pp": {key: value for key, value in delta.items()
                             if key not in ("boundary_LowVeg", "boundary_Tree")},
        "iou": iou,
        "boundary_iou": {name: band_iou[name] for name in ("LowVeg", "Tree", "Car")},
        "boundary_miou5": result["boundary"]["miou5"],
        "interior_miou5": result["interior"]["miou5"],
    }, indent=2))


if __name__ == "__main__":
    main()
