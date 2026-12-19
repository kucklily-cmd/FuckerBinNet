"""Remap x0bgs baseline checkpoint keys for EGSS decoder.b3 structure."""
from __future__ import annotations

import re
from typing import Dict


def remap_baseline_to_egss(state_dict: Dict[str, object]) -> Dict[str, object]:
    """Map ``decoder.b3.mamba.mamba.*`` -> ``decoder.b3.mamba.egss.mamba.mamba.*``."""
    out: Dict[str, object] = {}
    pat = re.compile(r'^(.*\.decoder\.b3\.mamba\.)mamba\.(.+)$')
    for key, value in state_dict.items():
        m = pat.match(key)
        if m:
            out[f'{m.group(1)}egss.mamba.mamba.{m.group(2)}'] = value
        else:
            out[key] = value
    return out


def load_egss_from_baseline(model, ckpt_path: str, map_location='cpu'):
    import torch

    ckpt = torch.load(ckpt_path, map_location=map_location)
    state = ckpt.get('state_dict') or ckpt
    remapped = remap_baseline_to_egss(state)
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    return dict(missing=missing, unexpected=unexpected)
