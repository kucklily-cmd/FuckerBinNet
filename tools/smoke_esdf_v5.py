"""End-to-end gradient smoke test for paired ESDF-V5 training."""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())

from geoseg.losses.esdf_v5_loss import (  # noqa: E402
    esdf_v5_pair_loss,
    make_environment_intervention,
)
from geoseg.models.esdf import ESDFV5  # noqa: E402
from tools.cfg import py2cfg  # noqa: E402


def main():
    os.environ.update({
        "USE_ESDF": "1",
        "USE_BCM": "0",
        "USE_BTC": "0",
        "ESDF_VERSION": "v5",
        "ESDF_STAGE": "environment",
        "ESDF_USE_FDU": "0",
        "USE_ESDF_V5_PAIR": "1",
        "V5_PRED_WEIGHT": "0.1",
        "V5_FEATURE_WEIGHT": "0.1",
        "V5_ENV_WEIGHT": "0.1",
        "V5_SEM_ADV_WEIGHT": "0.02",
        "V5_ENV_CLASS_ADV_WEIGHT": "0.01",
        "FREEZE_BASELINE": "0",
        "MAX_EPOCH": "1",
        "TRAIN_BS": "1",
        "VAL_BS": "1",
    })
    cfg = py2cfg(sys.argv[1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = cfg.net.to(device).train()
    sample = cfg.train_dataset[0]
    image = sample["img"].unsqueeze(0).to(device)
    mask = sample["gt_semantic_seg"].unsqueeze(0).to(device)
    image_aug, intervention = make_environment_intervention(image)

    logits_all = net(torch.cat([image, image_aug], dim=0))
    logits, logits_aug = logits_all.chunk(2, dim=0)
    loss = cfg.loss(logits, mask) + cfg.loss(logits_aug, mask)
    loss = loss + esdf_v5_pair_loss(
        net, logits, logits_aug, mask, intervention, cfg
    )
    assert torch.isfinite(loss), loss
    loss.backward()

    aux = net.decoder.last_esdf_aux
    assert aux["S"].shape[0] == 2
    assert aux["env_global"].shape[0] == 2
    semantic_grad = sum(
        float(p.grad.abs().sum())
        for p in net.decoder.esdf_mid.semantic.parameters()
        if p.grad is not None
    )
    environment_grad = sum(
        float(p.grad.abs().sum())
        for p in net.decoder.esdf_mid.environment.parameters()
        if p.grad is not None
    )
    backbone_grad = sum(
        float(p.grad.abs().sum())
        for p in net.backbone.parameters()
        if p.grad is not None
    )
    assert semantic_grad > 0, semantic_grad
    assert environment_grad > 0, environment_grad
    assert backbone_grad > 0, backbone_grad

    # The optional corrected stage must start as the semantic-only path.
    module = ESDFV5(16, stage="corrected", use_fdu=True).to(device).eval()
    feature = torch.randn(1, 16, 16, 16, device=device)
    detail = torch.randn_like(feature)
    with torch.no_grad():
        output, corrected_aux = module(feature, detail)
    identity_error = float((output - corrected_aux["S"]).abs().max())
    assert identity_error < 1e-6, identity_error

    print("loss", float(loss.detach()))
    print("semantic_grad", semantic_grad)
    print("environment_grad", environment_grad)
    print("backbone_grad", backbone_grad)
    print("correction_identity_error", identity_error)
    print("stats", net.last_esdf_losses)
    print("ESDF_V5_SMOKE_PASS")


if __name__ == "__main__":
    main()
