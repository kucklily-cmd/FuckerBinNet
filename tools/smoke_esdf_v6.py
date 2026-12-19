"""Smoke test for ESDF-V6 low/high residual decoupling, SupervisedBCM, and HWDEBypass."""
from __future__ import annotations

import torch

from geoseg.losses.esdf_v5_loss import (
    esdf_v5_pair_loss,
    make_environment_intervention,
)
from geoseg.models.esdf import ESDFV6LowHigh, HWDEBypass, SupervisedBCM


def main() -> None:
    torch.manual_seed(42)
    ch = 128
    esdf = ESDFV6LowHigh(ch=ch).eval()
    bcm = SupervisedBCM(ch=ch).eval()
    hwde = HWDEBypass(in_ch=3, x0_ch=ch, out_ch=ch).eval()

    feat = torch.randn(2, ch, 32, 32)
    bdy = torch.randn(2, ch, 32, 32)
    img = torch.randn(2, 3, 128, 128)
    x0 = torch.randn(2, ch, 32, 32)

    out_esdf, aux = esdf(feat, detail=bdy)
    out_bdy, edge_logits = bcm(out_esdf, bdy)
    out_hwde = hwde(img, x0=x0)

    err_esdf = (out_esdf - feat).abs().max().item()
    err_bcm = (out_bdy - bdy).abs().max().item()
    err_hwde = out_hwde.abs().max().item()
    assert err_esdf == 0.0, f"ESDFV6 init not identity: {err_esdf}"
    assert err_bcm == 0.0, f"SupervisedBCM init not identity: {err_bcm}"
    assert err_hwde == 0.0, f"HWDEBypass init not zero residual: {err_hwde}"
    assert out_hwde.shape == (2, ch, 32, 32)
    assert edge_logits.shape == (2, 1, 32, 32)

    mask = torch.randint(0, 5, (2, 128, 128))
    mask[:, 10:20, 10:20] = 4
    img_aug, inter = make_environment_intervention(img, mask=mask, protect_car=False)
    assert img_aug.shape == img.shape
    assert inter["field"].shape == (2, 1, 128, 128)

    class _DummyDec:
        pass

    class _DummyNet:
        pass

    class _Cfg:
        ignore_index = 6
        v5_pred_consistency_weight = 0.05
        v6_conf_pred_kl = True
        v5_feature_consistency_weight = 0.05
        v5_car_consistency_weight = 1.0
        v5_environment_weight = 0.10
        v5_correction_weight = 0.01
        v6_bcm_edge_weight = 0.10

    esdf.train()
    bcm.train()
    hwde.train()
    pair_img = torch.randn(4, 3, 128, 128, requires_grad=True)
    pair_x0 = torch.randn(4, ch, 32, 32, requires_grad=True)
    pair_feat = torch.randn(4, ch, 32, 32, requires_grad=True)
    pair_bdy = torch.randn(4, ch, 32, 32, requires_grad=True)

    out_pair, aux_pair = esdf(pair_feat, detail=pair_bdy)
    hwde_res = hwde(pair_img, x0=pair_x0)
    mod_bdy, edge_l = bcm(out_pair, pair_bdy + hwde_res)
    logits_all = torch.randn(4, 6, 128, 128, requires_grad=True) + mod_bdy[:, :6].repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)

    dec = _DummyDec()
    dec.esdf_mid = esdf
    dec.last_esdf_aux = aux_pair
    dec.last_bcm_edge_logits = [edge_l]
    net = _DummyNet()
    net.decoder = dec

    loss = esdf_v5_pair_loss(
        net, logits_all[:2], logits_all[2:], mask, inter, _Cfg()
    ) + logits_all.pow(2).mean()
    loss.backward()
    assert hwde.stem[0].weight.grad is not None and hwde.stem[0].weight.grad.abs().sum() > 0
    hwde_params = sum(p.numel() for p in hwde.parameters())
    print("ESDF_V6_HWDE_SMOKE_PASS", f"hwde_params={hwde_params}", net.last_esdf_losses)


if __name__ == "__main__":
    main()
