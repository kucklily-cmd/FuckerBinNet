"""Verify that S1b updates ESDF only and leaves the warm-started baseline fixed."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.getcwd())

from tools.cfg import py2cfg  # noqa: E402
from tools.warm_start import warm_start_from_ckpt  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    os.environ["FREEZE_BASELINE"] = "1"
    cfg = py2cfg(args.config)
    net = cfg.net
    warm_start_from_ckpt(net, args.checkpoint)
    trainable = [name for name, p in net.named_parameters() if p.requires_grad]
    assert trainable and all("decoder.esdf_mid." in name for name in trainable), trainable[:8]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device).train()
    assert net.decoder.esdf_mid.training
    assert not net.backbone.training
    assert not net.decoder.region_boundary_graph.training

    batch = cfg.train_dataset[0]
    image = batch["img"].unsqueeze(0).to(device)
    mask = batch["gt_semantic_seg"].unsqueeze(0).to(device)
    logits = net(image)
    loss = cfg.loss(logits, mask)
    loss.backward()

    bad_grads = [
        name for name, p in net.named_parameters()
        if "decoder.esdf_mid." not in name and p.grad is not None
    ]
    esdf_grads = [
        p.grad for name, p in net.named_parameters()
        if "decoder.esdf_mid." in name and p.grad is not None
    ]
    assert not bad_grads, bad_grads[:8]
    assert esdf_grads and all(torch.isfinite(g).all() for g in esdf_grads)
    print(f"trainable_tensors={len(trainable)}")
    print(f"esdf_grad_tensors={len(esdf_grads)}")
    print(f"loss={float(loss):.6f}")
    print("ESDF_V2_FROZEN_SMOKE_PASS")


if __name__ == "__main__":
    main()
