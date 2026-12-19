"""Identity and gradient checks for the redesigned ESDF-V3."""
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
        "ESDF_VERSION": "v3",
        "ESDF_STAGE": "semantic",
        "FREEZE_BASELINE": "1",
    })
    cfg = py2cfg(args.config)
    net = cfg.net
    warm_start_from_ckpt(net, args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device).eval()
    image = cfg.val_dataset[0]["img"].unsqueeze(0).to(device)

    esdf = net.decoder.esdf_mid
    with torch.no_grad():
        features = net.backbone(image)
        x0, x1, x3 = features
        mid = net.decoder.deep_to_mid(net.decoder.b3(x3.permute(0, 3, 1, 2)))
        out, _ = esdf(mid)
        identity_error = float((out - mid).abs().max())
        bands = esdf.fdu(mid)
        reconstruction_error = float((sum(bands) - mid).abs().max())
    assert identity_error < 1e-6, identity_error
    assert reconstruction_error < 2e-6, reconstruction_error

    net.train()
    sample = cfg.train_dataset[0]
    train_image = sample["img"].unsqueeze(0).to(device)
    mask = sample["gt_semantic_seg"].unsqueeze(0).to(device)
    logits = net(train_image)
    loss = cfg.loss(logits, mask)
    loss.backward()
    semantic_head_grad = esdf.router.semantic_head.weight.grad
    assert semantic_head_grad is not None
    assert torch.isfinite(semantic_head_grad).all()
    assert float(semantic_head_grad.abs().sum()) > 0
    bad_grads = [
        name for name, p in net.named_parameters()
        if "decoder.esdf_mid." not in name and p.grad is not None
    ]
    assert not bad_grads, bad_grads[:8]
    print(f"identity_error={identity_error:.3e}")
    print(f"fdu_reconstruction_error={reconstruction_error:.3e}")
    print(f"semantic_head_grad={float(semantic_head_grad.norm()):.3e}")
    print("ESDF_V3_SMOKE_PASS")


if __name__ == "__main__":
    main()
