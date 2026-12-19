"""Full-model identity smoke for ESDF-V2 on a warm-started mid-BGS checkpoint."""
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
    parser.add_argument("--backward", action="store_true")
    args = parser.parse_args()

    cfg = py2cfg(args.config)
    net = cfg.net
    warm_start_from_ckpt(net, args.checkpoint)
    assert net.decoder.x0_cascade_graph is None, "expected single mid-BGS, found BGS2"
    assert net.decoder.region_boundary_graph is not None, "mid-BGS is missing"
    assert net.decoder.esdf_mid is not None, "ESDF-V2 is missing"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device).eval()
    sample = cfg.val_dataset[0]["img"].unsqueeze(0).to(device)
    with torch.no_grad():
        logits_v2 = net(sample)
        esdf = net.decoder.esdf_mid
        net.decoder.esdf_mid = None
        logits_base = net(sample)
        net.decoder.esdf_mid = esdf
    if isinstance(logits_v2, tuple):
        logits_v2 = logits_v2[0]
        logits_base = logits_base[0]
    error = (logits_v2 - logits_base).abs().max().item()
    assert error < 1e-6, error

    print(f"device={device}")
    print(f"dataset={len(cfg.train_dataset)}/{len(cfg.val_dataset)}/{len(cfg.test_dataset)}")
    print(f"identity_logits_max_error={error:.3e}")
    print("single_mid_bgs=True")
    if args.backward:
        net.train()
        train_sample = cfg.train_dataset[0]
        image = train_sample["img"].unsqueeze(0).to(device)
        mask = train_sample["gt_semantic_seg"].unsqueeze(0).to(device)
        logits = net(image)
        primary = logits[0] if isinstance(logits, tuple) else logits
        seg_loss = cfg.loss(logits, mask)
        extra_loss = net.extra_loss(image, logits, mask)
        if extra_loss.requires_grad and float(extra_loss) != 0.0:
            net.zero_grad(set_to_none=True)
            extra_loss.backward()
            base_aux_grad = sum(
                float(param.grad.abs().sum())
                for name, param in net.named_parameters()
                if "decoder.esdf_mid." not in name and param.grad is not None
            )
            assert base_aux_grad == 0.0, base_aux_grad
            print(f"base_aux_grad={base_aux_grad:.1f}")
            net.zero_grad(set_to_none=True)
            logits = net(image)
            primary = logits[0] if isinstance(logits, tuple) else logits
            seg_loss = cfg.loss(logits, mask)
            extra_loss = net.extra_loss(image, logits, mask)
        (seg_loss + extra_loss).backward()
        inject_grad = net.decoder.esdf_mid.inject.weight.grad
        assert inject_grad is not None and torch.isfinite(inject_grad).all()
        print(f"seg_loss={float(seg_loss):.4f}")
        print(f"extra_loss={float(extra_loss):.4f}")
        print(f"logits_finite={bool(torch.isfinite(primary).all())}")
        print(f"inject_grad_norm={float(inject_grad.float().norm()):.3e}")
        print(f"aux_stats={net.last_esdf_losses}")
    print("ESDF_V2_FULL_SMOKE_PASS")


if __name__ == "__main__":
    main()
