"""Warm-start Geo-DSPP model from x0bgs / classic PyramidMamba checkpoint."""
from __future__ import annotations

from typing import Dict


def load_geo_dspp_from_baseline(model, ckpt_path: str, map_location='cpu'):
    """Load baseline weights with strict=False (new Geo-DSPP params stay at init)."""
    import torch

    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    state = ckpt.get('state_dict') or ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    return dict(missing=missing, unexpected=unexpected)


def summarize_missing(missing) -> Dict[str, int]:
    geo = sum(1 for k in missing if 'geo_dspp' in k)
    other = len(missing) - geo
    return {'geo_dspp': geo, 'other': other, 'total': len(missing)}
