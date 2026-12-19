"""Shape-filtered warm start: load every tensor whose name and shape match, report the rest."""
from collections import Counter

import torch


def _group(key: str) -> str:
    parts = key.split(".")
    return ".".join(parts[:2]) if parts[0] == "decoder" else parts[0]


def warm_start_from_ckpt(net, ckpt_path: str):
    state = torch.load(ckpt_path, map_location="cpu")
    state = state.get("state_dict", state)
    state = {k[4:] if k.startswith("net.") else k: v for k, v in state.items()}
    own = net.state_dict()
    loaded = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    shape_mismatch = [k for k in state if k in own and own[k].shape != state[k].shape]
    net.load_state_dict(loaded, strict=False)
    new_keys = [k for k in own if k not in loaded]
    print(f"[warm_start] {ckpt_path}")
    print(f"[warm_start] loaded {len(loaded)}/{len(own)} tensors, "
          f"shape-mismatch {len(shape_mismatch)}, ckpt-only {len(set(state) - set(own))}")
    if new_keys:
        print(f"[warm_start] new modules: {dict(Counter(_group(k) for k in new_keys))}")
    if shape_mismatch:
        print(f"[warm_start] shape-mismatch sample: {shape_mismatch[:8]}")
    return {"loaded": list(loaded), "new": new_keys, "mismatch": shape_mismatch}
