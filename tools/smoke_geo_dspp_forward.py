#!/usr/bin/env python3
"""Smoke test Geo-DSPP forward + warm-start key overlap."""
from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from geoseg.models.PyramidMamba import PyramidMamba
from tools.load_geo_dspp_pretrained import load_geo_dspp_from_baseline, summarize_missing


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = PyramidMamba(
        backbone_name='swin_base_patch4_window12_384.ms_in22k_ft_in1k',
        pretrained=False,
        num_classes=6,
        decoder_channels=128,
        last_feat_size=32,
        img_size=1024,
        use_region_boundary_graph=True,
        graph_at_mid_level=True,
        graph_pool_size=16,
        graph_init_scale=0.001,
        use_x0_cascade_graph=True,
        x0_cascade_graph_pool_size=48,
        x0_cascade_graph_init_scale=0.0005,
        use_geo_dspp=True,
        geo_dspp_prior_ch=32,
    ).to(device)
    net.eval()

    ckpt = os.path.join(
        ROOT,
        'model_weights/potsdam/potsdam-graph-ohem-split11-e90-x0bgs/'
        'potsdam-graph-ohem-split11-e90-x0bgs-v1.ckpt',
    )
    if os.path.isfile(ckpt):
        # wrap as lightning-like module state: load into net via fake module
        class _M(torch.nn.Module):
            def __init__(self, n):
                super().__init__()
                self.net = n
        m = _M(net)
        # remap keys: state_dict may be prefixed with 'net.'
        raw = torch.load(ckpt, map_location='cpu', weights_only=False)
        state = raw.get('state_dict') or raw
        if any(k.startswith('net.') for k in state):
            missing, unexpected = m.load_state_dict(state, strict=False)
            info = dict(missing=missing, unexpected=unexpected)
        else:
            missing, unexpected = net.load_state_dict(state, strict=False)
            info = dict(missing=missing, unexpected=unexpected)
        print('warm-start', summarize_missing(info['missing']), 'unexpected', len(info['unexpected']))

    rgb = torch.randn(1, 3, 1024, 1024, device=device)
    ndsm = torch.rand(1, 1, 1024, 1024, device=device)
    with torch.no_grad():
        out = net(rgb, ndsm=ndsm)
        out_rgb = net(rgb, ndsm=None)
    print('out', tuple(out.shape), 'rgb_only', tuple(out_rgb.shape))
    print('geo_dspp ok')


if __name__ == '__main__':
    main()
