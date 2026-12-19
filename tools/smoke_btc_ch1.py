"""Chapter 1: boundary-conditioned Delta on the single-row mid-BGS scan."""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())

from tools.cfg import py2cfg  # noqa: E402


def main():
    os.environ.update({
        "USE_BTC": "1",
        "USE_ESDF": "0",
        "USE_BCM": "0",
        "BTC_LAMBDA": "0.1",
        "FREEZE_BASELINE": "0",
    })
    cfg = py2cfg("config/vaihingen/thesis_esdfr.py")
    net = cfg.net
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device).train()
    gamma = net.decoder.b3.mamba.delta_head.gamma_trans
    assert float(gamma.detach().abs()) == 0.0
    sample = cfg.train_dataset[0]
    image = sample["img"].unsqueeze(0).to(device)
    mask = sample["gt_semantic_seg"].unsqueeze(0).to(device)
    logits = net(image)
    extra = net.extra_loss(image, logits, mask)
    (cfg.loss(logits, mask) + extra).backward()
    assert gamma.grad is not None and float(gamma.grad.abs()) > 0
    print(f"gamma={float(gamma.detach()):.3e}")
    print(f"gamma_grad={float(gamma.grad):.3e}")
    print(f"btc_loss={float(extra):.6f}")
    print("BTC_CH1_SMOKE_PASS")


if __name__ == "__main__":
    main()
