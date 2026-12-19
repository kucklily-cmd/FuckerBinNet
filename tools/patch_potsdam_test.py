#!/usr/bin/env python3
"""Fix potsdam_test d4 TTA for fixed 1024 input (no Scale)."""
from pathlib import Path

p = Path('/data/TeamMember/lm/sy/project/GeoSeg-main/potsdam_test.py')
text = p.read_text()

old = """    elif args.tta == \"d4\":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip(),
                # tta.Rotate90(angles=[90]),
                tta.Scale(scales=[0.75, 1.0, 1.25, 1.5], interpolation='bicubic', align_corners=False)
            ]
        )"""

new = """    elif args.tta == \"d4\":
        # D4 dihedral TTA (flips + rotations); Scale removed for fixed 1024 Swin input
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip(),
                tta.Rotate90(angles=[90, 180, 270]),
            ]
        )"""

if old not in text:
    if 'tta.Rotate90(angles=[90, 180, 270])' in text:
        print('already patched')
    else:
        raise SystemExit('d4 block not found')
else:
    text = text.replace(old, new, 1)
    p.write_text(text)
    print('patched d4 TTA (no Scale)')
