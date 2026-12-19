#!/usr/bin/env python3
"""Visualize EGSS elevation grad cues and B/C modulation heatmaps."""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

GEOSEG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, GEOSEG_ROOT)


def load_sample(data_root: str, tile: str):
    from geoseg.datasets.potsdam_dataset import PotsdamDataset
    import albumentations as albu

    ds = PotsdamDataset(
        data_root=data_root,
        mode='val',
        transform=lambda img, mask, ndsm=None: (
            albu.Compose([albu.Normalize()])(image=np.array(img), mask=np.array(mask))['image'],
            np.array(mask),
            np.array(ndsm)[..., 0] if ndsm is not None else None,
        ),
        ndsm_tile_root='/home/sy/datasets/potsdam/1_DSM_normalisation',
        ndsm_stats_path='experiments/potsdam/ndsm_train_stats.json',
        tile_filter=[tile],
    )
    item = ds[0]
    img = torch.from_numpy(item['img']).permute(2, 0, 1).float().unsqueeze(0)
    ndsm = torch.from_numpy(item['ndsm']).float().unsqueeze(0).unsqueeze(0)
    return img, ndsm


def extract_maps(model, img, ndsm, device):
    from geoseg.models.egss_mamba import EgssHeightEncoder, build_elevation_gate

    model.eval()
    img = img.to(device)
    ndsm = ndsm.to(device)
    with torch.no_grad():
        feats = model.backbone(img)
        x3 = feats[-1].permute(0, 3, 1, 2)
        h, w = x3.shape[-2:]
        egss = model.decoder.b3.mamba.egss
        e2d = egss.elev_encoder(F.interpolate(ndsm, size=(1024, 1024), mode='bilinear', align_corners=False))
        e2d = F.interpolate(e2d, size=(h, w), mode='bilinear', align_corners=False)
        e_seq = e2d.flatten(2).transpose(1, 2)
        dB, dC = egss.param_head(e_seq)
        gate = build_elevation_gate(F.interpolate(ndsm, size=(h, w), mode='bilinear', align_corners=False))
        grad = EgssHeightEncoder.build_height_cues(
            F.interpolate(ndsm, size=(h, w), mode='bilinear', align_corners=False), cue_mode='all'
        )[:, 1:2]

    def to_map(t):
        if t is None:
            return None
        return t.abs().mean(dim=-1).view(h, w).cpu().numpy()

    return {
        'grad': grad[0, 0].cpu().numpy(),
        'gate': gate[0, 0].cpu().numpy(),
        'dB': to_map(dB),
        'dC': to_map(dC),
    }


def save_panel(maps: dict, out_path: str):
    keys = [k for k in ('grad', 'gate', 'dB', 'dC') if maps.get(k) is not None]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4))
    if len(keys) == 1:
        axes = [axes]
    for ax, k in zip(axes, keys):
        im = ax.imshow(maps[k], cmap='magma')
        ax.set_title(k)
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'Wrote {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='EGSS config path')
    parser.add_argument('--ckpt', default=None, help='Optional EGSS or full checkpoint')
    parser.add_argument('--tile', default='2_10')
    parser.add_argument('--out', default='experiments/potsdam/egss_viz/panel.png')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    from tools.utils import py2cfg
    from geoseg.models.PyramidMamba import PyramidMamba

    cfg = py2cfg(args.config)
    net = cfg.net
    if args.ckpt:
        state = torch.load(args.ckpt, map_location='cpu')
        sd = state.get('state_dict') or state.get('egss') or state
        if any(k.startswith('net.') for k in sd):
            net.load_state_dict({k.replace('net.', ''): v for k, v in sd.items() if k.startswith('net.')}, strict=False)
        elif 'egss' in state:
            net.decoder.b3.mamba.egss.load_state_dict(state['egss'])
        else:
            net.load_state_dict(sd, strict=False)

    img, ndsm = load_sample('data/potsdam/train', args.tile)
    maps = extract_maps(net, img, ndsm, args.device)
    save_panel(maps, args.out)


if __name__ == '__main__':
    main()
