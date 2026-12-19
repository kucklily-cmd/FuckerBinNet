"""Identity and gradient check for BCM in front of mid-BGS."""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())

from tools.cfg import py2cfg  # noqa: E402
from tools.warm_start import warm_start_from_ckpt  # noqa: E402


def main():
    os.environ.update({
        "USE_BCM": "1",
        "USE_ESDF": "0",
        "USE_BTC": "0",
        "FREEZE_BASELINE": "1",
        "ESDF_TRAIN_FILTER": "bcm_mid",
    })
    cfg = py2cfg(sys.argv[1])
    net = cfg.net
    warm_start_from_ckpt(net, sys.argv[2])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device).eval()
    image = cfg.val_dataset[0]["img"].unsqueeze(0).to(device)
    bcm = net.decoder.bcm_mid
    with torch.no_grad():
        region = torch.randn(1, 128, 32, 32, device=device)
        boundary = torch.randn(1, 128, 32, 32, device=device)
        gated, _ = bcm(region, boundary)
        error = float((gated - boundary).abs().max())
    assert error < 1e-5, error
    net.train()
    sample = cfg.train_dataset[0]
    train_image = sample["img"].unsqueeze(0).to(device)
    mask = sample["gt_semantic_seg"].unsqueeze(0).to(device)
    logits = net(train_image)
    cfg.loss(logits, mask).backward()
    grad = bcm.net[-1].weight.grad
    assert grad is not None and float(grad.abs().sum()) > 0
    leaked = [
        name for name, param in net.named_parameters()
        if param.grad is not None and "bcm_mid." not in name
    ]
    assert not leaked, leaked[:8]
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"identity_error={error:.3e}")
    print(f"bcm_grad={float(grad.norm()):.3e}")
    print(f"trainable={trainable}")
    print("BCM_SMOKE_PASS")


if __name__ == "__main__":
    main()
