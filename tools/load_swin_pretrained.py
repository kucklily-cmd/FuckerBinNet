"""Load timm Swin-Base weights from local safetensors (offline)."""
import os
import re

import torch


def _map_swin_key(key: str) -> str:
    key = key[6:] if key.startswith('model.') else key
    if key.startswith('head.'):
        return key
    m = re.match(r'^layers\.(\d+)\.(.*)$', key)
    if m:
        return f"layers_{m.group(1)}.{m.group(2)}"
    return key


def load_swin_pretrained(backbone, weights_path=None):
    """Load HF/timm safetensors into a timm features-only Swin backbone."""
    if weights_path is None:
        weights_path = os.environ.get(
            'SWIN_WEIGHTS_PATH',
            '/home/sy/.cache/huggingface/hub/models--timm--swin_base_patch4_window12_384.ms_in22k_ft_in1k/snapshots/local/model.safetensors',
        )
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f'Swin weights not found: {weights_path}')

    try:
        from safetensors.torch import load_file
        state = load_file(weights_path)
    except ImportError:
        state = torch.load(weights_path, map_location='cpu')

    model_sd = backbone.state_dict()
    filtered = {}
    for k, v in state.items():
        candidates = (k, _map_swin_key(k))
        for ck in candidates:
            if ck in model_sd and v.shape == model_sd[ck].shape:
                filtered[ck] = v
                break

    missing = set(model_sd.keys()) - set(filtered.keys())
    backbone.load_state_dict(filtered, strict=False)
    print(f'[load_swin_pretrained] loaded {len(filtered)}/{len(model_sd)} keys from {weights_path}')
    if len(filtered) < len(model_sd) * 0.5:
        print(f'[WARN] low match ratio; missing sample: {list(missing)[:5]}')
    return backbone
