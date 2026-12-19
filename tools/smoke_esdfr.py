"""ESDF-R smoke: identity at warm start, loss terms, memory/time per step on real Potsdam."""
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
from tools.cfg import py2cfg  # noqa: E402
from tools.warm_start import warm_start_from_ckpt  # noqa: E402

cfg = py2cfg("config/potsdam/thesis_esdfr.py")
net = cfg.net
warm_start_from_ckpt(net, os.environ["PRETRAINED_X0BGS"])
net = net.cuda()
loader = torch.utils.data.DataLoader(cfg.train_dataset, batch_size=cfg.train_batch_size,
                                     shuffle=True, num_workers=2)
it = iter(loader)
batch = next(it)
img = batch["img"].cuda()

net.eval()
with torch.no_grad():
    with_esdf = net(img)
    esdf = net.decoder.esdf_mid
    net.decoder.esdf_mid = None
    baseline = net(img)
    net.decoder.esdf_mid = esdf
diff = (with_esdf - baseline).abs().max().item()
print(f"[identity] max|logits(E1) - logits(x0bgs)| = {diff:.2e} -> {'PASS' if diff < 1e-4 else 'FAIL'}")

net.train()
opt = torch.optim.AdamW(net.parameters(), lr=1e-5)
torch.cuda.reset_peak_memory_stats()
times = []
for step in range(4):
    if step:
        batch = next(it)
    img = batch["img"].cuda()
    mask = batch["gt_semantic_seg"].cuda()
    torch.cuda.synchronize()
    t0 = time.time()
    logits = net(img)
    l_seg = cfg.loss(logits, mask)
    l_extra = net.extra_loss(img, logits, mask)
    (l_seg + l_extra).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    times.append(time.time() - t0)
    stats = {k: round(float(v), 4) for k, v in net.last_esdf_losses.items()}
    print(f"[step {step}] L_seg {float(l_seg):.4f} extra {float(l_extra):.4f} {stats}")
print(f"bs={cfg.train_batch_size} sec/step {sum(times[1:]) / 3:.2f} "
      f"peak_mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
print("SMOKE PASS" if diff < 1e-4 else "SMOKE FAIL")
