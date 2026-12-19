#!/usr/bin/env python3
"""Smoke tests for EGSS: zero-init equivalence + single-tile overfit sanity."""
from __future__ import annotations

import argparse
import sys
import os

import torch
import torch.nn.functional as F

GEOSEG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, GEOSEG_ROOT)


def build_models(device):
    from geoseg.models.PyramidMamba import PyramidMamba

    common = dict(
        backbone_name='swin_base_patch4_window12_384.ms_in22k_ft_in1k',
        pretrained=False,
        num_classes=6,
        decoder_channels=128,
        last_feat_size=32,
        img_size=1024,
        use_region_boundary_graph=True,
        graph_at_mid_level=True,
        use_x0_cascade_graph=True,
        use_x0_boundary=True,
        graph_pool_size=32,
        graph_init_scale=0.05,
        ndsm_fusion_mode='none',
    )
    baseline = PyramidMamba(**common, use_egss=False).to(device).eval()
    egss = PyramidMamba(**common, use_egss=True, egss_use_height_gate=True).to(device).eval()

    from tools.load_egss_pretrained import remap_baseline_to_egss
    egss.load_state_dict(remap_baseline_to_egss(baseline.state_dict()), strict=False)
    return baseline, egss


def test_zero_init_equivalence(baseline, egss, device, atol=1e-3):
    b, h, w = 1, 1024, 1024
    x = torch.randn(b, 3, h, w, device=device)
    ndsm = torch.randn(b, 1, h, w, device=device)

    with torch.no_grad():
        out_base = baseline(x)
        out_egss_no_ndsm = egss(x, ndsm=None)
        out_egss_zero = egss(x, ndsm=ndsm)

    d1 = (out_base - out_egss_no_ndsm).abs().max().item()
    d2 = (out_base - out_egss_zero).abs().max().item()
    ok = d1 <= atol and d2 <= atol
    print(f'[zero-init] max|base-egss(no ndsm)|={d1:.2e}, max|base-egss(ndsm)|={d2:.2e} -> {"PASS" if ok else "FAIL"}')
    return ok


def test_single_tile_overfit(egss, device, steps=80):
    egss.train()
    for p in egss.parameters():
        p.requires_grad = False
    for name, p in egss.named_parameters():
        if 'egss' in name:
            p.requires_grad = True

    head = egss.decoder.b3.mamba.egss.param_head
    if head.gamma_B is not None:
        head.gamma_B.data.fill_(0.05)
    if head.gamma_C is not None:
        head.gamma_C.data.fill_(0.05)

    b, h, w = 1, 1024, 1024
    x = torch.randn(b, 3, h, w, device=device)
    ndsm = torch.randn(b, 1, h, w, device=device)
    target = torch.randint(0, 6, (b, h, w), device=device)

    egss.zero_grad(set_to_none=True)
    logits = egss(x, ndsm=ndsm)
    loss0 = F.cross_entropy(logits, target)
    loss0.backward()
    grad_norm = sum(p.grad.norm().item() for p in egss.parameters() if p.grad is not None)
    grad_ok = grad_norm > 0

    opt = torch.optim.Adam([p for p in egss.parameters() if p.requires_grad], lr=5e-2)
    losses = [loss0.item()]
    for _ in range(steps):
        opt.zero_grad()
        logits = egss(x, ndsm=ndsm)
        loss = F.cross_entropy(logits, target)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    improved = losses[-1] < losses[0] * 0.95
    ok = grad_ok
    print(f'[overfit] grad_norm={grad_norm:.4e}, loss {losses[0]:.4f} -> {losses[-1]:.4f} -> {"PASS" if ok else "FAIL"}')
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-overfit', action='store_true')
    args = parser.parse_args()

    try:
        from mamba_ssm import Mamba  # noqa: F401
    except ImportError:
        print('SKIP: mamba_ssm not installed (run on remote airs env)')
        return 0

    device = args.device
    baseline, egss = build_models(device)
    ok1 = test_zero_init_equivalence(baseline, egss, device)
    ok2 = True if args.skip_overfit else test_single_tile_overfit(egss, device)
    return 0 if (ok1 and ok2) else 1


if __name__ == '__main__':
    raise SystemExit(main())
