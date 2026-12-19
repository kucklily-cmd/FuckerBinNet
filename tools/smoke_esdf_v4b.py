"""Identity and auxiliary-gradient checks for the complete ESDF-V4B."""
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
    parser.add_argument(
        "--stage", default="dual",
        choices=("dual", "canonical", "spatial", "boundary", "mixture"),
    )
    args = parser.parse_args()
    os.environ.update({
        "ESDF_VERSION": "v4",
        "ESDF_STAGE": args.stage,
        "ESDF_LAMBDA_C": "0" if args.stage in ("spatial", "boundary") else "0.1",
        "ESDF_LAMBDA_E": "0" if args.stage in ("spatial", "boundary") else "0.1",
        "ESDF_LAMBDA_D": "0" if args.stage in ("spatial", "boundary") else "0.01",
        "FREEZE_BASELINE": "0" if args.stage == "mixture" else "1",
        "USE_ESDF": "1",
    })
    if args.stage == "spatial":
        os.environ["ESDF_TRAIN_FILTER"] = "spatial_environment"
    elif args.stage == "boundary":
        os.environ["ESDF_TRAIN_FILTER"] = "boundary_gate"
    else:
        os.environ.pop("ESDF_TRAIN_FILTER", None)
    cfg = py2cfg(args.config)
    net = cfg.net
    if args.stage != "mixture":
        warm_start_from_ckpt(net, args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device).eval()
    image = cfg.val_dataset[0]["img"].unsqueeze(0).to(device)
    if args.stage == "mixture":
        esdf = net.decoder.esdf_mid
        with torch.no_grad():
            feature = net.esdf_mid_input(image)
            output, _ = esdf(feature)
            error = float((output - feature).abs().max())
        assert error < 1e-6, error
        net.train()
        sample = cfg.train_dataset[0]
        train_image = sample["img"].unsqueeze(0).to(device)
        mask = sample["gt_semantic_seg"].unsqueeze(0).to(device)
        logits = net(train_image)
        extra = net.extra_loss(train_image, logits, mask)
        (cfg.loss(logits, mask) + extra).backward()
        inject_grad = esdf.semantic.inject.weight.grad
        assert inject_grad is not None and float(inject_grad.abs().sum()) > 0
        optimizer = torch.optim.AdamW(esdf.parameters(), lr=1e-4)
        optimizer.step()
        net.zero_grad(set_to_none=True)
        logits = net(train_image)
        extra = net.extra_loss(train_image, logits, mask)
        (cfg.loss(logits, mask) + extra).backward()
        bank_grad = esdf.canonical_bank.grad
        assert bank_grad is not None and float(bank_grad.abs().sum()) > 0
        print(f"identity_error={error:.3e}")
        print(f"bank_grad={float(bank_grad.norm()):.3e}")
        print("ESDF_V4M_SMOKE_PASS")
        return

    if args.stage == "boundary":
        esdf = net.decoder.esdf_mid
        with torch.no_grad():
            feature = net.esdf_mid_input(image)
            _, aux = esdf(feature)
            boundary = torch.randn_like(feature)
            gated = esdf.boundary_gate(aux["F_e"], boundary)
            gate_error = float((gated - boundary).abs().max())
        assert gate_error < 1e-6, gate_error
        net.train()
        sample = cfg.train_dataset[0]
        train_image = sample["img"].unsqueeze(0).to(device)
        mask = sample["gt_semantic_seg"].unsqueeze(0).to(device)
        logits = net(train_image)
        cfg.loss(logits, mask).backward()
        gate_grad = esdf.boundary_gate.scale.weight.grad
        assert gate_grad is not None and float(gate_grad.abs().sum()) > 0
        leaked = [
            name for name, param in net.named_parameters()
            if param.grad is not None and "boundary_gate." not in name
        ]
        assert not leaked, leaked[:8]
        trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f"gate_error={gate_error:.3e}")
        print(f"gate_grad={float(gate_grad.norm()):.3e}")
        print(f"trainable={trainable}")
        print("ESDF_V4G_SMOKE_PASS")
        return

    if args.stage == "spatial":
        esdf = net.decoder.esdf_mid
        with torch.no_grad():
            feature = net.esdf_mid_input(image)
            output, aux = esdf(feature)
            spatial_error = float(aux["spatial"].abs().max())
            canonical = esdf.canonical_environment.expand(
                feature.shape[0], -1, feature.shape[-2], feature.shape[-1]
            )
            reference = feature + esdf.semantic.inject(
                esdf.reconstruct(esdf.encode_semantic(feature), canonical) - feature
            )
            match = float((output - reference).abs().max())
        assert spatial_error < 1e-6, spatial_error
        assert match < 1e-5, match
        net.train()
        sample = cfg.train_dataset[0]
        train_image = sample["img"].unsqueeze(0).to(device)
        mask = sample["gt_semantic_seg"].unsqueeze(0).to(device)
        logits = net(train_image)
        extra = net.extra_loss(train_image, logits, mask)
        cfg.loss(logits, mask).backward()
        spatial_grad = esdf.spatial_environment.net[-1].weight.grad
        assert spatial_grad is not None and float(spatial_grad.abs().sum()) > 0
        leaked = [
            name for name, param in net.named_parameters()
            if param.grad is not None and "spatial_environment." not in name
        ]
        assert not leaked, leaked[:8]
        trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f"spatial_error={spatial_error:.3e}")
        print(f"v4r_match={match:.3e}")
        print(f"spatial_grad={float(spatial_grad.norm()):.3e}")
        print(f"trainable={trainable}")
        print("ESDF_V4S_SMOKE_PASS")
        return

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
    (cfg.loss(logits, mask) + extra).backward()
    environment_grad = net.decoder.esdf_mid.environment.net[0].weight.grad
    if args.stage == "canonical":
        optimizer = torch.optim.AdamW(net.decoder.esdf_mid.parameters(), lr=1e-4)
        optimizer.step()
        net.zero_grad(set_to_none=True)
        logits = net(train_image)
        extra = net.extra_loss(train_image, logits, mask)
        (cfg.loss(logits, mask) + extra).backward()
        canonical_grad = net.decoder.esdf_mid.canonical_environment.grad
        environment_grad = net.decoder.esdf_mid.environment.net[0].weight.grad
        assert canonical_grad is not None and float(canonical_grad.abs().sum()) > 0
        print(f"canonical_grad={float(canonical_grad.norm()):.3e}")
    assert environment_grad is not None and float(environment_grad.abs().sum()) > 0
    leaked = [
        name for name, param in net.named_parameters()
        if "decoder.esdf_mid." not in name and param.grad is not None
    ]
    assert not leaked, leaked[:8]
    print(f"identity_error={error:.3e}")
    print(f"aux_loss={float(extra):.6f}")
    print(f"stats={net.last_esdf_losses}")
    print("ESDF_V4B_SMOKE_PASS")


if __name__ == "__main__":
    main()
