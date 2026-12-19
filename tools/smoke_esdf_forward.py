#!/usr/bin/env python3
"""Smoke: ESDF / BCM unit forward+backward, optional full PyramidMamba."""
from __future__ import annotations

import argparse
import os
import sys

import torch

GEOSEG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, GEOSEG_ROOT)


def _has_mamba():
    try:
        import mamba_ssm  # noqa: F401
        return True
    except Exception:
        return False


def test_fdu_dspp_bcm(device):
    from geoseg.models.esdf import BCM, DSPP, DualAdaptiveRouter, FrequencyDecompositionUnit

    dspp = DSPP(in_chs=64, dim=32, last_feat_size=8).to(device)
    fdu = FrequencyDecompositionUnit().to(device)
    dar = DualAdaptiveRouter(dspp.out_ch).to(device)
    bcm = BCM(32).to(device)
    x = torch.randn(2, 64, 8, 8, device=device, requires_grad=True)
    ctx = dspp(x)
    f_l, f_m, f_h = fdu(ctx)
    f_s0, f_e0, alpha, _beta = dar(ctx, f_l, f_m, f_h)
    assert f_s0.shape == ctx.shape and alpha.shape[1] == 3
    r1, r2 = fdu.boundaries()
    assert float(r1) < float(r2)
    region = torch.randn(2, 32, 16, 16, device=device)
    boundary = torch.randn(2, 32, 16, 16, device=device)
    b2, _conf = bcm(region, boundary)
    (f_s0.mean() + f_e0.mean() + b2.mean()).backward()
    print(
        f"[fdu-dar] ctx={tuple(ctx.shape)} r1={float(r1):.3f} r2={float(r2):.3f} "
        f"alpha={tuple(alpha.shape)} -> PASS"
    )
    return True


def test_esdf_block(device):
    if not _has_mamba():
        print("[esdf-block] skip (mamba_ssm not installed)")
        return True
    from geoseg.models.esdf import DSPP, ESDF

    dspp = DSPP(in_chs=64, dim=32, last_feat_size=8).to(device)
    esdf = ESDF(ch=dspp.out_ch, d_state=8, d_conv=4, expand=2).to(device)
    x = torch.randn(2, 64, 8, 8, device=device, requires_grad=True)
    y, aux = esdf(dspp(x))
    assert y.shape[1] == dspp.out_ch
    assert abs(float(esdf.gamma)) < 1e-8
    y.mean().backward()
    print(f"[esdf-block] clean={tuple(y.shape)} G_e={tuple(aux['G_e'].shape)} -> PASS")
    return True


def test_decoder_block(device):
    if not _has_mamba():
        print("[block] skip (mamba_ssm not installed)")
        return True
    from geoseg.models.PyramidMamba import Block

    blk = Block(
        in_chs=64, dim=32, hidden_ch=64, out_ch=32, last_feat_size=8, use_esdf=True,
    ).to(device)
    x = torch.randn(2, 64, 8, 8, device=device)
    y = blk(x)
    assert y.shape == (2, 32, 8, 8), y.shape
    assert blk.last_esdf_aux is not None
    y.mean().backward()
    print(f"[block] out={tuple(y.shape)} gamma={float(blk.esdf.gamma):.2e} -> PASS")
    return True


def test_gamma_noop(device):
    if not _has_mamba():
        print("[sgb-zero] skip (mamba_ssm not installed)")
        return True
    from geoseg.models.esdf import ESDF

    esdf = ESDF(ch=32, d_state=8).to(device).eval()
    x = torch.randn(1, 32, 8, 8, device=device)
    with torch.no_grad():
        y, aux = esdf(x)
        diff = (y - aux["F_s"]).abs().max().item()
    ok = diff < 1e-5
    print(f"[sgb-zero] max|F_clean-F_s|={diff:.2e} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    ok = (
        test_fdu_dspp_bcm(device)
        and test_esdf_block(device)
        and test_decoder_block(device)
        and test_gamma_noop(device)
    )
    if args.full:
        from geoseg.models.PyramidMamba import PyramidMamba
        net = PyramidMamba(
            backbone_name="swin_base_patch4_window12_384.ms_in22k_ft_in1k",
            pretrained=False,
            num_classes=6,
            decoder_channels=128,
            last_feat_size=32,
            img_size=1024,
            use_region_boundary_graph=True,
            graph_at_mid_level=True,
            use_x0_cascade_graph=True,
            use_esdf=True,
            use_bcm=True,
            esdf_lambda_c=0.0,
        ).to(device)
        net.train()
        img = torch.randn(1, 3, 1024, 1024, device=device)
        logits = net(img)
        extra = net.extra_loss(img, logits)
        (logits.mean() + extra).backward()
        print(f"[full] logits={tuple(logits.shape)} extra={float(extra):.4f} -> PASS")
    print("ALL PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
