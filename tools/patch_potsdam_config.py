#!/usr/bin/env python3
"""Ensure potsdam config reads PRETRAINED_CKPT_PATH from env."""
from pathlib import Path

CFG = Path('/data/TeamMember/lm/sy/project/GeoSeg-main/config/potsdam/pyramidmamba_swin.py')
text = CFG.read_text()
old = 'pretrained_ckpt_path = None'
new = 'pretrained_ckpt_path = os.environ.get(\'PRETRAINED_CKPT_PATH\') or None'
if old in text:
    text = text.replace(old, new, 1)
    CFG.write_text(text)
    print('updated pretrained_ckpt_path env support')
elif new in text:
    print('already updated')
else:
    raise SystemExit('pretrained_ckpt_path line not found')
