#!/usr/bin/env python3
"""Port bglocal (RegionBoundaryChannelGraph) and OHEM loss to GeoSeg-main."""
import argparse
import shutil
from pathlib import Path

GEOSEG_ROOT = Path('/data/TeamMember/lm/sy/project/GeoSeg-main')
EXP_ROOT = Path(__file__).resolve().parents[1]

OHEM_CLASS = '''
class OhemSoftCrossEntropyLoss(nn.Module):
    """Online hard example mining on top of label-smoothed cross entropy."""

    def __init__(self, smooth_factor=0.05, ignore_index=-100, prob_thresh=0.7,
                 min_kept_ratio=1.0 / 16.0, dim=1):
        super().__init__()
        self.smooth_factor = smooth_factor
        self.ignore_index = ignore_index
        self.min_kept_ratio = min_kept_ratio
        self.dim = dim
        self.loss_thresh = -math.log(prob_thresh)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        log_prob = F.log_softmax(input, dim=self.dim)
        pixel_loss = label_smoothed_nll_loss(
            log_prob,
            target,
            epsilon=self.smooth_factor,
            ignore_index=self.ignore_index,
            reduction="none",
            dim=self.dim,
        ).view(-1)

        valid_mask = (target != self.ignore_index).view(-1)
        valid_loss = pixel_loss[valid_mask]
        if valid_loss.numel() == 0:
            return input.sum() * 0.0

        n_min = max(int(valid_loss.numel() * self.min_kept_ratio), 1)
        hard_loss = valid_loss[valid_loss > self.loss_thresh]
        if hard_loss.numel() < n_min:
            hard_loss, _ = valid_loss.topk(n_min)
        return hard_loss.mean()
'''


def patch_useful_loss(useful_path: Path):
    text = useful_path.read_text(encoding='utf-8')
    if 'class OhemSoftCrossEntropyLoss' in text:
        print(f'already patched: {useful_path}')
        return
    if 'import math' not in text:
        text = 'import math\n' + text
    marker = 'class EdgeLoss'
    if marker not in text:
        raise SystemExit(f'marker {marker!r} not found in {useful_path}')
    text = text.replace(marker, OHEM_CLASS.strip() + '\n\n\n' + marker, 1)
    useful_path.write_text(text, encoding='utf-8')
    print(f'patched OHEM -> {useful_path}')


def patch_losses_init(init_path: Path):
    text = init_path.read_text(encoding='utf-8')
    if 'OhemSoftCrossEntropyLoss' in text and 'import OhemSoftCrossEntropyLoss,  *' not in text:
        print(f'already patched: {init_path}')
        return
    # repair bad prior patch
    text = text.replace('from .useful_loss import OhemSoftCrossEntropyLoss,  *', 'from .useful_loss import *')
    if 'OhemSoftCrossEntropyLoss' not in text:
        if 'from .useful_loss import *' in text:
            text = text.replace(
                'from .useful_loss import *',
                'from .useful_loss import *\nfrom .useful_loss import OhemSoftCrossEntropyLoss',
                1,
            )
        else:
            text += '\nfrom .useful_loss import OhemSoftCrossEntropyLoss\n'
    init_path.write_text(text, encoding='utf-8')
    print(f'patched exports -> {init_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--geoseg-root', type=Path, default=GEOSEG_ROOT)
    parser.add_argument('--exp-root', type=Path, default=EXP_ROOT)
    args = parser.parse_args()

    geoseg = args.geoseg_root
    src_model = args.exp_root / 'geoseg' / 'models' / 'PyramidMamba.py'
    dst_model = geoseg / 'geoseg' / 'models' / 'PyramidMamba.py'
    bak_model = dst_model.with_suffix('.py.bak_pre_bglocal')

    if not src_model.is_file():
        raise SystemExit(f'missing {src_model}')
    if dst_model.is_file() and not bak_model.is_file():
        shutil.copy2(dst_model, bak_model)
        print(f'backup -> {bak_model}')
    if src_model.resolve() != dst_model.resolve():
        shutil.copy2(src_model, dst_model)
        print(f'deployed PyramidMamba -> {dst_model}')
    else:
        print(f'PyramidMamba already at {dst_model}; skipping copy')

    patch_useful_loss(geoseg / 'geoseg' / 'losses' / 'useful_loss.py')
    patch_losses_init(geoseg / 'geoseg' / 'losses' / '__init__.py')
    print('bglocal port complete')


if __name__ == '__main__':
    main()
