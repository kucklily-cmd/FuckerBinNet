"""Smoke on AutoDL: thesis_esdf config + real Potsdam batch + x0bgs warm start."""
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
from tools.cfg import py2cfg  # noqa: E402

CKPT = ("/root/autodl-tmp/sy_ckpts/sy_thesis_ckpts/potsdam-graph-ohem-split11-e90-x0bgs/"
        "potsdam-graph-ohem-split11-e90-x0bgs.ckpt")

cfg = py2cfg("config/potsdam/thesis_esdf.py")
net = cfg.net
print("train patches", len(cfg.train_dataset), "val patches", len(cfg.val_dataset),
      "test patches", len(cfg.test_dataset))

sd = torch.load(CKPT, map_location="cpu")
sd = sd.get("state_dict", sd)
sd = {k[4:] if k.startswith("net.") else k: v for k, v in sd.items()}
own = net.state_dict()
shared = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
res = net.load_state_dict(shared, strict=False)
print(f"warm start: loaded {len(shared)}/{len(own)} tensors; "
      f"new (missing) {len(res.missing_keys)}; ckpt-only {len(set(sd) - set(own))}")
print("  new-module sample:", sorted({k.split('.')[1] if k.startswith('decoder.') else k.split('.')[0]
                                     for k in res.missing_keys})[:12])

net = net.cuda().train()
batch = next(iter(torch.utils.data.DataLoader(cfg.train_dataset, batch_size=2, shuffle=True,
                                              num_workers=2)))
img = batch["img"].cuda()
mask = batch["gt_semantic_seg"].cuda()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
logits = net(img)
pred = logits[0] if isinstance(logits, tuple) else logits
l_seg = cfg.loss(logits, mask)
l_extra = net.extra_loss(img, logits, mask)
(l_seg + l_extra).backward()
torch.cuda.synchronize()
print(f"img {tuple(img.shape)} logits {tuple(pred.shape)} "
      f"L_seg {float(l_seg):.4f} extra {float(l_extra):.4f} "
      f"time {time.time() - t0:.1f}s peak_mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
print("SMOKE PASS")
