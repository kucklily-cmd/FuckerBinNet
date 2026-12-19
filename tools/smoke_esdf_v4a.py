"""Identity, consistency-gradient, and baseline-isolation checks for ESDF-V4A."""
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
    os.environ.update({
        "ESDF_VERSION": "v4",
        "ESDF_STAGE": "semantic",
        "ESDF_LAMBDA_C": "0.1",
        "FREEZE_BASELINE": "1",
        "USE_ESDF": "1",
    })
    cfg = py2cfg(args.config)
    net = cfg.net
    warm_start_from_ckpt(net, args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device).eval()
    image = cfg.val_dataset[0]["img"].unsqueeze(0).to(device)
    with torch.no_grad():
        feature = net.esdf_mid_input(image)
        output, _ = net.decoder.esdf_mid(feature)
    error = float((output - feature).abs().max())
    assert error < 1e-6, error

    net.train()
    sample = cfg.train_dataset[0]
    train_image = sample["img"].unsqueeze(0).to(device)
    mask = sample["gt_semantic_seg"].unsqueeze(0).to(device)
    logits = net(train_image)
    extra = net.extra_loss(train_image, logits, mask)
    extra.backward()
    encoder_grad = net.decoder.esdf_mid.local[0].weight.grad
    assert encoder_grad is not None and float(encoder_grad.abs().sum()) > 0
    leaked = [
        name for name, param in net.named_parameters()
        if "decoder.esdf_mid." not in name and param.grad is not None
    ]
    assert not leaked, leaked[:8]
    print(f"identity_error={error:.3e}")
    print(f"consistency_loss={float(extra):.6f}")
    print(f"encoder_grad={float(encoder_grad.norm()):.3e}")
    print("ESDF_V4A_SMOKE_PASS")


if __name__ == "__main__":
    main()
