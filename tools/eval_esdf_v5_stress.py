"""Evaluate a checkpoint on fixed-strength pixel-aligned environment stress."""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from geoseg.losses.esdf_v5_loss import make_environment_intervention  # noqa: E402
from tools.cfg import py2cfg  # noqa: E402
from tools.metric import Evaluator  # noqa: E402
from tools.warm_start import warm_start_from_ckpt  # noqa: E402


def reset_seed(seed=1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(net, loader, device, severity):
    metric_original = Evaluator(num_class=6)
    metric_stress = Evaluator(num_class=6)
    same = both_correct = valid_count = 0
    reset_seed()
    for batch in loader:
        image = batch["img"].to(device)
        mask = batch["gt_semantic_seg"].to(device)
        stressed, _ = make_environment_intervention(
            image, strength_scale=severity
        )
        logits = net(image)
        logits_stress = net(stressed)
        if isinstance(logits, tuple):
            logits = logits[0]
        if isinstance(logits_stress, tuple):
            logits_stress = logits_stress[0]
        pred = logits.argmax(dim=1)
        pred_stress = logits_stress.argmax(dim=1)
        valid = mask.ne(6)
        same += int(((pred == pred_stress) & valid).sum())
        both_correct += int(((pred == mask) & (pred_stress == mask) & valid).sum())
        valid_count += int(valid.sum())
        for i in range(mask.shape[0]):
            gt = mask[i].cpu().numpy()
            metric_original.add_batch(gt, pred[i].cpu().numpy())
            metric_stress.add_batch(gt, pred_stress[i].cpu().numpy())
    original_iou = metric_original.Intersection_over_Union()[:-1]
    stress_iou = metric_stress.Intersection_over_Union()[:-1]
    return {
        "severity": severity,
        "original_mIoU": float(np.nanmean(original_iou)),
        "stress_mIoU": float(np.nanmean(stress_iou)),
        "drop": float(np.nanmean(stress_iou) - np.nanmean(original_iou)),
        "original_per_class": original_iou.tolist(),
        "stress_per_class": stress_iou.tolist(),
        "prediction_consistency": same / max(valid_count, 1),
        "both_correct": both_correct / max(valid_count, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-w", "--weights", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--severity", nargs="+", type=float, default=[0.5, 1.0, 1.5])
    args = parser.parse_args()
    cfg = py2cfg(args.config)
    warm_start_from_ckpt(cfg.net, args.weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = cfg.net.to(device).eval()
    results = [evaluate(net, cfg.val_loader, device, s) for s in args.severity]
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
