"""Evaluate one warm-start checkpoint on a config's complete validation set."""
import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.getcwd())

from tools.cfg import py2cfg  # noqa: E402
from tools.metric import Evaluator  # noqa: E402
from tools.warm_start import warm_start_from_ckpt  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    cfg = py2cfg(args.config)
    net = cfg.net
    warm_start_from_ckpt(net, args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device).eval()
    evaluator = Evaluator(cfg.num_classes)

    with torch.inference_mode():
        for batch in tqdm(cfg.val_loader, desc="validation"):
            image = batch["img"].to(device, non_blocking=True)
            mask = batch["gt_semantic_seg"].cpu().numpy()
            logits = net(image)
            if isinstance(logits, tuple):
                logits = logits[0]
            pred = logits.argmax(dim=1).cpu().numpy()
            evaluator.add_batch(mask, pred)

    iou = evaluator.Intersection_over_Union()
    f1 = evaluator.F1()
    print(f"mIoU={float(np.nanmean(iou)):.8f}")
    print(f"mean_F1={float(np.nanmean(f1)):.8f}")
    print(f"OA={float(evaluator.OA()):.8f}")
    for name, class_iou, class_f1 in zip(cfg.classes, iou, f1):
        print(f"{name}: IoU={float(class_iou):.8f} F1={float(class_f1):.8f}")


if __name__ == "__main__":
    main()
