"""Load timm DINOv2 weights from local safetensors (offline)."""
import os

import torch


def load_dinov2_pretrained(backbone, weights_path=None):
    if weights_path is None:
        weights_path = os.environ.get(
            'DINO_WEIGHTS_PATH',
            '/home/sy/.cache/huggingface/hub/models--timm--vit_small_patch14_dinov2.lvd142m/snapshots/local/model.safetensors',
        )
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f'DINOv2 weights not found: {weights_path}')

    try:
        from safetensors.torch import load_file
        state = load_file(weights_path)
    except ImportError:
        state = torch.load(weights_path, map_location='cpu')

    model_sd = backbone.state_dict()
    filtered = {}
    for k, v in state.items():
        ck = k[6:] if k.startswith('model.') else k
        if ck in model_sd and v.shape == model_sd[ck].shape:
            filtered[ck] = v
        elif k in model_sd and v.shape == model_sd[k].shape:
            filtered[k] = v

    backbone.load_state_dict(filtered, strict=False)
    print(f'[load_dinov2_pretrained] loaded {len(filtered)}/{len(model_sd)} keys from {weights_path}')
    return backbone
