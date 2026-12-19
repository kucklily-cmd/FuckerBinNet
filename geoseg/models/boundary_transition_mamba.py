"""Boundary-Transition Conditioned Mamba (thesis Ch.1) + FCSS scan (Ch.2).

Chapter 1 only writes the discretisation step ``Δ`` from a shared boundary
prior.  Chapter 2 keeps that Δ path and additionally conditions B, C, and
4-direction fusion from a local spectrum field.  Both chapters share one
``selective_scan_fn``; there is no frequency-axis Mamba.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    from mamba_ssm import Mamba
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:  # pragma: no cover
    Mamba = None
    selective_scan_fn = None

try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:  # pragma: no cover
    causal_conv1d_fn = None

from geoseg.models.egss_mamba import _scan_flips, _scan_unflip
from geoseg.models.freq_cond_scan import (
    FeatureInjectHead,
    FreqSplitControl,
    FrequencyParamHead,
    LocalFrequencyMamba,
    LocalSpectrumCue,
    ScanSteerHead,
    SpectrumGateHead,
    spectrum_jump_along_scan,
)


SCAN_MODES_4 = ('forward', 'reverse', 'col_major', 'col_major_rev')


def boundary_crossing_along_scan(edge: torch.Tensor, mode: str) -> torch.Tensor:
    """e_t = max(E_π(t), E_π(t-1)) along one SS2D direction. edge: B,1,H,W → B,L,1."""
    b, _, h, w = edge.shape
    seq = edge.flatten(2).transpose(1, 2)  # B,L,1
    flipped, tag = _scan_flips(seq, h, w, mode)
    prev = F.pad(flipped[:, :-1], (0, 0, 1, 0))
    crossing = torch.maximum(flipped, prev)
    crossing[:, 0] = flipped[:, 0]
    return _scan_unflip(crossing, h, w, tag)


class SharedBoundaryPyramid(nn.Module):
    """HED/RCF-style boundary field (not a claimed contribution).

    Side heads sit on native Swin scales (1/4, 1/8, 1/32), fuse at 1/4, then
    bilinear-resample E to each scan/graph scale.  Replaces the old single-scale
    3×3 + max-pool(E8) path, which thickened E32.  Inference uses the fused map;
    side logits are kept for deep supervision.
    """

    def __init__(self, ch0: int, ch1: int, ch3: int, decoder_ch: int = 128):
        super().__init__()
        gn = 8 if decoder_ch % 8 == 0 else 1

        def stem(in_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_ch, decoder_ch, 3, padding=1, bias=False),
                nn.GroupNorm(gn, decoder_ch),
                nn.GELU(),
                nn.Conv2d(decoder_ch, decoder_ch, 3, padding=1, bias=False),
                nn.GroupNorm(gn, decoder_ch),
                nn.GELU(),
            )

        self.feat4 = stem(ch0)
        self.feat8 = stem(ch1)
        self.feat32 = stem(ch3)
        self.head4 = nn.Conv2d(decoder_ch, 1, 1)
        self.head8 = nn.Conv2d(decoder_ch, 1, 1)
        self.head32 = nn.Conv2d(decoder_ch, 1, 1)
        self.fuse = nn.Conv2d(3, 1, 1)

    def forward(self, x0: torch.Tensor, x1: torch.Tensor, x3: torch.Tensor) -> Dict[str, torch.Tensor]:
        f4 = self.feat4(x0)
        f8 = self.feat8(x1)
        f32 = self.feat32(x3)
        logits4 = self.head4(f4)
        logits8 = self.head8(f8)
        logits32 = self.head32(f32)
        h4, w4 = logits4.shape[-2:]
        fused = self.fuse(torch.cat([
            logits4,
            F.interpolate(logits8, size=(h4, w4), mode='bilinear', align_corners=False),
            F.interpolate(logits32, size=(h4, w4), mode='bilinear', align_corners=False),
        ], dim=1))
        hw8, hw32 = logits8.shape[-2:], logits32.shape[-2:]
        return {
            'feat4': f4,
            'feat8': f8,
            'feat32': f32,
            'logits4': logits4,
            'logits8': logits8,
            'logits32': logits32,
            'logits_fuse': fused,
            'prob4': torch.sigmoid(fused),
            'prob8': torch.sigmoid(F.interpolate(fused, size=hw8, mode='bilinear', align_corners=False)),
            'prob32': torch.sigmoid(F.interpolate(fused, size=hw32, mode='bilinear', align_corners=False)),
        }


class BoundaryDeltaHead(nn.Module):
    """γ=0 → ordinary Mamba Δ.  Crossing residual is added *before* softplus."""

    def __init__(self):
        super().__init__()
        self.gamma_trans = nn.Parameter(torch.zeros(1))

    def forward(self, crossing_seq: torch.Tensor) -> torch.Tensor:
        return self.gamma_trans * crossing_seq


class ConditionedMamba(nn.Module):
    """Wrap ``mamba_ssm.Mamba`` and residual-modulate Δ / B / C on one scan.

    ``bc_mode='mul'`` (Chapter 2 default): B,C are rescaled, not replaced.
    ``bc_mode='add'``: EGSS-style residual, kept for ablation.
    Chapter 1 still adds to Δ before softplus; Chapter 2 must not touch Δ.
    """

    def __init__(self, mamba: nn.Module, bc_mode: str = 'mul'):
        super().__init__()
        if Mamba is None:
            raise ImportError('mamba_ssm is required for ConditionedMamba')
        if bc_mode not in ('mul', 'add'):
            raise ValueError(f'unknown bc_mode: {bc_mode}')
        self.mamba = mamba
        self.bc_mode = bc_mode

    def forward(
        self,
        hidden_states: torch.Tensor,
        d_dt: Optional[torch.Tensor] = None,
        dB: Optional[torch.Tensor] = None,
        dC: Optional[torch.Tensor] = None,
        inference_params=None,
    ) -> torch.Tensor:
        if d_dt is None and dB is None and dC is None:
            return self.mamba(hidden_states, inference_params=inference_params)
        return self._forward_conditioned(hidden_states, d_dt, dB, dC)

    @staticmethod
    def _mix_bc(param: torch.Tensor, delta: torch.Tensor, mode: str) -> torch.Tensor:
        g = delta.transpose(1, 2).to(dtype=param.dtype)
        if mode == 'mul':
            return param * (1.0 + g)
        return param + g

    def _forward_conditioned(
        self,
        hidden_states: torch.Tensor,
        d_dt: Optional[torch.Tensor],
        dB: Optional[torch.Tensor],
        dC: Optional[torch.Tensor],
    ) -> torch.Tensor:
        m = self.mamba
        batch, seqlen, dim = hidden_states.shape

        xz = rearrange(
            m.in_proj.weight @ rearrange(hidden_states, 'b l d -> d (b l)'),
            'd (b l) -> b d l',
            l=seqlen,
        )
        if m.in_proj.bias is not None:
            xz = xz + rearrange(m.in_proj.bias.to(dtype=xz.dtype), 'd -> d 1')

        x, z = xz.chunk(2, dim=1)
        if causal_conv1d_fn is not None:
            x = causal_conv1d_fn(
                x=x,
                weight=rearrange(m.conv1d.weight, 'd 1 w -> d w'),
                bias=m.conv1d.bias,
                activation='silu',
            )
        else:
            x = m.act(m.conv1d(x)[..., :seqlen])

        x_dbl = m.x_proj(rearrange(x, 'b d l -> (b l) d'))
        dt, B, C = torch.split(x_dbl, [m.dt_rank, m.d_state, m.d_state], dim=-1)
        dt = m.dt_proj.weight @ dt.t()
        dt = rearrange(dt, 'd (b l) -> b d l', l=seqlen)
        B = rearrange(B, '(b l) dstate -> b dstate l', l=seqlen).contiguous()
        C = rearrange(C, '(b l) dstate -> b dstate l', l=seqlen).contiguous()

        if d_dt is not None:
            dt = dt + d_dt.transpose(1, 2).to(dtype=dt.dtype)
        if dB is not None:
            B = self._mix_bc(B, dB, self.bc_mode)
        if dC is not None:
            C = self._mix_bc(C, dC, self.bc_mode)

        A = -torch.exp(m.A_log.float())
        y = selective_scan_fn(
            x,
            dt,
            A,
            B,
            C,
            m.D.float(),
            z=z,
            delta_bias=m.dt_proj.bias.float(),
            delta_softplus=True,
            return_last_state=False,
        )
        y = rearrange(y, 'b d l -> b l d')
        return m.out_proj(y)


def _map_to_seq(x2d: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if x2d is None:
        return None
    return x2d.flatten(2).transpose(1, 2).contiguous()


def _seq_to_map(seq: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, l, c = seq.shape
    return seq.transpose(1, 2).reshape(b, c, h, w)


class BTCFCSSCore(nn.Module):
    """One spatial Mamba whose Δ / B / C / 4-dir weights are content-conditioned."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        scan_mode: str = 'ss2d_4dir',
        use_freq_cond: bool = True,
        cue_mode: str = 'local',
        window_size: int = 8,
        stride: int = 4,
        use_flatness: bool = True,
        cut_mode: str = 'fixed',
        mod_b: bool = True,
        mod_c: bool = True,
        use_scan_steer: bool = True,
        use_spectral_jump: bool = True,
        inject_mode: str = 'param',
        use_ffd_control: bool = False,
        bc_mode: str = 'mul',
        steer_mode: str = 'dir_write',
        read_suppress: bool = True,
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError('mamba_ssm is required for BTC/FCSS')
        if inject_mode not in ('param', 'feature'):
            raise ValueError(f'unknown inject_mode: {inject_mode}')
        if bc_mode not in ('mul', 'add'):
            raise ValueError(f'unknown bc_mode: {bc_mode}')
        if steer_mode not in ('dir_write', 'fuse', 'both', 'off'):
            raise ValueError(f'unknown steer_mode: {steer_mode}')
        self.scan_mode = scan_mode
        self.use_freq_cond = bool(use_freq_cond)
        self.inject_mode = inject_mode
        self.bc_mode = bc_mode
        if not use_scan_steer:
            steer_mode = 'off'
        self.steer_mode = steer_mode if use_freq_cond else 'off'
        self.use_scan_steer = self.steer_mode in ('fuse', 'both')
        self.use_dir_write = self.steer_mode in ('dir_write', 'both')
        self.use_spectral_jump = bool(use_spectral_jump and use_freq_cond and inject_mode == 'param')
        self.d_state = d_state
        self.delta_head = BoundaryDeltaHead()
        self.mamba = ConditionedMamba(
            Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, use_fast_path=True),
            bc_mode=bc_mode,
        )
        if scan_mode == 'ss2d_4dir':
            self.dir_fuse = nn.Linear(d_model, d_model, bias=False)
            nn.init.eye_(self.dir_fuse.weight)
        else:
            self.dir_fuse = None

        if self.use_freq_cond:
            self.spectrum = LocalSpectrumCue(
                in_ch=d_model, window_size=window_size, stride=stride,
                cue_mode=cue_mode, use_flatness=use_flatness, cut_mode=cut_mode,
            )
            use_add_head = inject_mode == 'param' and bc_mode == 'add'
            use_mul_head = inject_mode == 'param' and bc_mode == 'mul'
            self.freq_head = FrequencyParamHead(d_state, mod_b=mod_b, mod_c=mod_c) if use_add_head else None
            self.gate_head = SpectrumGateHead(
                mod_b=mod_b, mod_c=mod_c,
                use_jump=self.use_spectral_jump,
                use_dir_write=self.use_dir_write,
                read_suppress=read_suppress,
            ) if use_mul_head else None
            self.steer_head = ScanSteerHead() if self.use_scan_steer else None
            self.feat_inject = FeatureInjectHead(d_model) if inject_mode == 'feature' else None
            self.ffd_control = FreqSplitControl(d_model) if use_ffd_control else None
        else:
            self.spectrum = None
            self.freq_head = None
            self.gate_head = None
            self.steer_head = None
            self.feat_inject = None
            self.ffd_control = None

        self.last_cues: Dict[str, torch.Tensor] = {}
        self.last_dir_w: Optional[torch.Tensor] = None

    def _extract_cues(self, feat: torch.Tensor):
        self._ffd_skip = None
        if self.ffd_control is not None:
            low, mixed = self.ffd_control(feat)
            self._ffd_skip = mixed - low
            feat = low
        cues = self.spectrum(feat) if self.spectrum is not None else {}
        self.last_cues = cues
        return cues, feat

    def _freq_modifiers(
        self,
        cues: Dict[str, torch.Tensor],
        boundary_prob: Optional[torch.Tensor],
        mode: str,
        h: int,
        w: int,
        dB_base: Optional[torch.Tensor] = None,
        dC_base: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not cues or self.feat_inject is not None:
            return dB_base, dC_base
        if self.gate_head is not None:
            jump = interior = None
            if self.use_spectral_jump:
                spec = torch.cat([cues['e_lo'], cues['e_mid'], cues['e_hi']], dim=1)
                jump = spectrum_jump_along_scan(spec, mode, h, w)
                if boundary_prob is not None:
                    bp = boundary_prob
                    if bp.shape[-2:] != (h, w):
                        bp = F.interpolate(bp, size=(h, w), mode='bilinear', align_corners=False)
                    interior = (1.0 - bp).clamp(0.0, 1.0)
            dB = self.gate_head.write_gate(cues, mode, jump=jump, interior=interior)
            dC = self.gate_head.read_gate(cues)
            return dB, dC
        dB, dC = dB_base, dC_base
        return dB, dC

    def _dt_for_mode(self, boundary_prob: Optional[torch.Tensor], mode: str, h: int, w: int) -> Optional[torch.Tensor]:
        if boundary_prob is None:
            return None
        bp = boundary_prob
        if bp.shape[-2:] != (h, w):
            bp = F.interpolate(bp, size=(h, w), mode='bilinear', align_corners=False)
        if bp.shape[1] != 1:
            bp = bp.mean(dim=1, keepdim=True)
        crossing = boundary_crossing_along_scan(bp, mode)
        d_dt = self.delta_head(crossing)
        return d_dt

    def _steer_weights(self, cues: Optional[Dict[str, torch.Tensor]], h: int, w: int) -> Optional[torch.Tensor]:
        if self.steer_head is None or not cues:
            return None
        w4 = self.steer_head(cues)
        if w4.shape[-2:] != (h, w):
            w4 = F.interpolate(w4, size=(h, w), mode='bilinear', align_corners=False)
        self.last_dir_w = w4
        return w4

    def _prepare_cues(self, feat_map: torch.Tensor, seq: torch.Tensor):
        cues: Dict[str, torch.Tensor] = {}
        if self.use_freq_cond and self.spectrum is not None:
            cues, feat_map = self._extract_cues(feat_map)
            if self.feat_inject is not None:
                feat_map = self.feat_inject(feat_map, cues)
                seq = feat_map.flatten(2).transpose(1, 2).contiguous()
        dB_base = dC_base = None
        if cues and self.freq_head is not None and self.feat_inject is None:
            dB_base, dC_base = self.freq_head(cues)
        return feat_map, seq, cues, dB_base, dC_base

    def forward_single(
        self,
        seq: torch.Tensor,
        feat_map: torch.Tensor,
        boundary_prob: Optional[torch.Tensor],
    ) -> torch.Tensor:
        h, w = feat_map.shape[-2], feat_map.shape[-1]
        feat_map, seq, cues, dB_base, dC_base = self._prepare_cues(feat_map, seq)
        d_dt = self._dt_for_mode(boundary_prob, 'forward', h, w)
        dB, dC = self._freq_modifiers(cues, boundary_prob, 'forward', h, w, dB_base, dC_base)
        return self.mamba(seq, d_dt=d_dt, dB=_map_to_seq(dB), dC=_map_to_seq(dC))

    def forward_4dir(
        self,
        seq: torch.Tensor,
        feat_map: torch.Tensor,
        boundary_prob: Optional[torch.Tensor],
    ) -> torch.Tensor:
        h, w = feat_map.shape[-2], feat_map.shape[-1]
        feat_map, seq, cues, dB_base, dC_base = self._prepare_cues(feat_map, seq)
        dir_w = self._steer_weights(cues if cues else None, h, w)
        outs = []
        for i, mode in enumerate(SCAN_MODES_4):
            d_dt = self._dt_for_mode(boundary_prob, mode, h, w)
            dB, dC = self._freq_modifiers(cues, boundary_prob, mode, h, w, dB_base, dC_base)
            s_flip, tag = _scan_flips(seq, h, w, mode)
            dt_flip = _scan_flips(d_dt, h, w, mode)[0] if d_dt is not None else None
            db_seq, dc_seq = _map_to_seq(dB), _map_to_seq(dC)
            db_flip = _scan_flips(db_seq, h, w, mode)[0] if db_seq is not None else None
            dc_flip = _scan_flips(dc_seq, h, w, mode)[0] if dc_seq is not None else None
            y = self.mamba(s_flip, d_dt=dt_flip, dB=db_flip, dC=dc_flip)
            y = _scan_unflip(y, h, w, tag)
            if dir_w is not None:
                w_i = dir_w[:, i:i + 1].flatten(2).transpose(1, 2)
                y = y * w_i
            outs.append(y)
        stacked = torch.stack(outs, dim=0)
        fused = stacked.sum(dim=0) if dir_w is not None else stacked.mean(dim=0)
        return self.dir_fuse(fused)

    def forward(
        self,
        seq: torch.Tensor,
        feat_map: torch.Tensor,
        boundary_prob: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.scan_mode == 'ss2d_4dir':
            y = self.forward_4dir(seq, feat_map, boundary_prob)
        else:
            y = self.forward_single(seq, feat_map, boundary_prob)
        if getattr(self, '_ffd_skip', None) is not None:
            y = y + self._ffd_skip.flatten(2).transpose(1, 2)
        return y


def semantic_boundary(mask: torch.Tensor, ignore_index: int = 6) -> torch.Tensor:
    """GT class-transition map. Predicted boundaries are not used."""
    if mask.dim() == 4 and mask.shape[1] == 1:
        mask = mask[:, 0]
    valid = mask != ignore_index
    edge = torch.zeros(mask.shape[0], 1, mask.shape[1], mask.shape[2], device=mask.device, dtype=torch.float32)
    right = (mask[:, :, 1:] != mask[:, :, :-1]) & valid[:, :, 1:] & valid[:, :, :-1]
    down = (mask[:, 1:, :] != mask[:, :-1, :]) & valid[:, 1:, :] & valid[:, :-1, :]
    edge[:, :, :, 1:] = torch.maximum(edge[:, :, :, 1:], right.unsqueeze(1).float())
    edge[:, :, 1:, :] = torch.maximum(edge[:, :, 1:, :], down.unsqueeze(1).float())
    return edge


def boundary_transition_consistency_loss(
    feat: torch.Tensor,
    gt_boundary: torch.Tensor,
    scan_mode: str = 'forward',
) -> torch.Tensor:
    """Supervise scan retention with *GT* edges, never predicted interior/boundary masks.

    Interior pairs should keep cosine similarity high; GT crossings should drop it.
    """
    if gt_boundary.shape[-2:] != feat.shape[-2:]:
        gt_boundary = F.interpolate(gt_boundary.float(), size=feat.shape[-2:], mode='nearest')
    if gt_boundary.dim() == 3:
        gt_boundary = gt_boundary.unsqueeze(1)
    b, c, h, w = feat.shape
    seq = feat.flatten(2).transpose(1, 2)
    edge = gt_boundary.flatten(2).transpose(1, 2)
    flipped, tag = _scan_flips(seq, h, w, scan_mode)
    edge_f, _ = _scan_flips(edge, h, w, scan_mode)
    prev = F.pad(flipped[:, :-1], (0, 0, 1, 0))
    sim = F.cosine_similarity(flipped, prev, dim=-1)
    cross = torch.maximum(edge_f, F.pad(edge_f[:, :-1], (0, 0, 1, 0))).squeeze(-1).clamp(0.0, 1.0)
    # high sim inside, low sim on crossings
    loss_in = ((1.0 - cross) * (1.0 - sim).clamp_min(0.0).pow(2)).mean()
    loss_bd = (cross * sim.clamp_min(0.0).pow(2)).mean()
    return loss_in + loss_bd


class BoundaryConditionedPyramid(nn.Module):
    """BCPP: pyramid pooling whose statistic is interior-weighted by (1-E).

    Vanilla PPM averages a whole coarse cell, so a building and a road are
    already mixed *before* BTC can forget at the interface.  Interior pooling

        pool(x ⊙ (1-E)) / pool(1-E)

    makes coarse context region-dominated.  β=0 recovers ordinary PPM, so
    BCPP+BTC is one block: prepare scan context, then forget on crossings.
    This is not RSAP (strips are for BGS nodes after the scan).
    """

    def __init__(self, in_chs: int, dim: int, last_feat_size: int = 32):
        super().__init__()
        from geoseg.models.PyramidMamba import ConvBNReLU

        scales = list(range(1, last_feat_size, max(1, last_feat_size // 4)))
        if 1 not in scales:
            scales = [1] + scales
        self.scales = tuple(int(s) for s in scales)
        self.pool_len = len(self.scales)
        self.stem = ConvBNReLU(in_chs, dim, kernel_size=1)
        self.posts = nn.ModuleList(
            ConvBNReLU(in_chs, dim, kernel_size=1) for _ in self.scales[1:]
        )
        self.beta = nn.Parameter(torch.zeros(self.pool_len))

    def reset_init(self):
        with torch.no_grad():
            self.beta.zero_()

    @staticmethod
    def _interior_pool(feat: torch.Tensor, interior: torch.Tensor, size: int) -> torch.Tensor:
        num = F.adaptive_avg_pool2d(feat * interior, size)
        den = F.adaptive_avg_pool2d(interior, size).clamp_min(1e-4)
        return num / den

    def forward(self, x: torch.Tensor, boundary_prob: Optional[torch.Tensor] = None) -> torch.Tensor:
        _, _, h, w = x.shape
        interior = None
        if boundary_prob is not None:
            e = boundary_prob
            if e.shape[-2:] != (h, w):
                e = F.interpolate(e, size=(h, w), mode='bilinear', align_corners=False)
            if e.shape[1] != 1:
                e = e.mean(dim=1, keepdim=True)
            interior = (1.0 - e.clamp(0.0, 1.0)).clamp(1e-4, 1.0)

        outs = [x]
        for i, k in enumerate(self.scales):
            feat = self.stem(x) if i == 0 else x
            vanilla = F.adaptive_avg_pool2d(feat, k)
            if interior is None:
                pooled = vanilla
            else:
                interior_p = self._interior_pool(feat, interior, k)
                pooled = vanilla + self.beta[i] * (interior_p - vanilla)
            pooled = F.interpolate(pooled, (h, w), mode='bilinear', align_corners=False)
            if i > 0:
                pooled = self.posts[i - 1](pooled)
            outs.append(pooled)
        return torch.cat(outs, dim=1)


class BTCFCSSMambaLayer(nn.Module):
    """Chapter-1 scan block: BCPP (context) + BTC (forget at crossings).

    Drop-in for ``MambaLayer``.  Frequency-axis Mamba is optional and, by
    default, runs later at 1/8 rather than inside this block.
    """

    def __init__(
        self,
        in_chs: int = 512,
        dim: int = 128,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        last_feat_size: int = 32,
        scan_mode: str = 'ss2d_4dir',
        use_freq_cond: bool = True,
        cue_mode: str = 'local',
        window_size: int = 8,
        stride: int = 4,
        use_flatness: bool = True,
        cut_mode: str = 'fixed',
        mod_b: bool = True,
        mod_c: bool = True,
        use_scan_steer: bool = True,
        use_spectral_jump: bool = True,
        inject_mode: str = 'param',
        use_ffd_control: bool = False,
        bc_mode: str = 'mul',
        steer_mode: str = 'off',
        read_suppress: bool = True,
        use_freq_mamba: bool = True,
        use_spectrum_gate: bool = False,
        freq_readout: str = 'hier',
        freq_scope: str = 'local',
        freq_place: str = 'post',
        freq_interior_gate: bool = True,
        pyramid_windows=(8, 16),
        fuse_mode: str = 'radial',
        use_bcpp: bool = True,
    ):
        super().__init__()
        from geoseg.models.PyramidMamba import ConvBNReLU

        self.use_bcpp = bool(use_bcpp)
        if self.use_bcpp:
            self.bcpp = BoundaryConditionedPyramid(in_chs, dim, last_feat_size)
            self.pool_len = self.bcpp.pool_len
            self.pool_layers = None
        else:
            self.bcpp = None
            scales = list(range(1, last_feat_size, max(1, last_feat_size // 4)))
            if 1 not in scales:
                scales = [1] + scales
            self.pool_len = len(scales)
            self.pool_layers = nn.ModuleList()
            self.pool_layers.append(nn.Sequential(
                ConvBNReLU(in_chs, dim, kernel_size=1),
                nn.AdaptiveAvgPool2d(1),
            ))
            for pool_scale in scales[1:]:
                self.pool_layers.append(nn.Sequential(
                    nn.AdaptiveAvgPool2d(pool_scale),
                    ConvBNReLU(in_chs, dim, kernel_size=1),
                ))
        d_model = dim * self.pool_len + in_chs
        # Spectrum-gate FCSS is an ablation; Chapter 2 default is frequency-axis Mamba.
        self.core = BTCFCSSCore(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            scan_mode=scan_mode,
            use_freq_cond=bool(use_spectrum_gate and use_freq_cond),
            cue_mode=cue_mode,
            window_size=window_size,
            stride=stride,
            use_flatness=use_flatness,
            cut_mode=cut_mode,
            mod_b=mod_b,
            mod_c=mod_c,
            use_scan_steer=use_scan_steer,
            use_spectral_jump=use_spectral_jump,
            inject_mode=inject_mode,
            use_ffd_control=use_ffd_control,
            bc_mode=bc_mode,
            steer_mode=steer_mode,
            read_suppress=read_suppress,
        )
        self.freq_place = str(freq_place)
        if self.freq_place not in ('post', 'parallel', 'mid'):
            raise ValueError(f'unknown freq_place: {freq_place}')
        self.freq_mamba = None
        if use_freq_cond and use_freq_mamba and self.freq_place in ('post', 'parallel'):
            self.freq_mamba = LocalFrequencyMamba(
                in_ch=d_model,
                window_size=window_size,
                stride=stride,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                readout=freq_readout,
                scope=freq_scope,
                interior_gate=freq_interior_gate and self.freq_place == 'post',
                pyramid_windows=pyramid_windows,
                fuse_mode=fuse_mode,
            )

    def forward(self, x: torch.Tensor, boundary_prob: Optional[torch.Tensor] = None) -> torch.Tensor:
        _, _, h, w = x.shape
        if self.use_bcpp:
            fused = self.bcpp(x, boundary_prob=boundary_prob)
        else:
            ppm_out = [x]
            for p in self.pool_layers:
                pool_out = F.interpolate(p(x), (h, w), mode='bilinear', align_corners=False)
                ppm_out.append(pool_out)
            fused = torch.cat(ppm_out, dim=1)
        seq = fused.flatten(2).transpose(1, 2).contiguous()
        y = _seq_to_map(self.core(seq, fused, boundary_prob=boundary_prob), h, w)
        if self.freq_mamba is None:
            return y
        if self.freq_place == 'parallel':
            y_freq = self.freq_mamba(fused, boundary_prob=None)
            return y + (y_freq - fused)
        return self.freq_mamba(y, boundary_prob=boundary_prob)


class BTCFCSSBlock(nn.Module):
    def __init__(self, in_chs=512, dim=128, hidden_ch=512, out_ch=128, drop=0.1, **core_kwargs):
        super().__init__()
        from geoseg.models.PyramidMamba import ConvFFN

        self.mamba = BTCFCSSMambaLayer(in_chs=in_chs, dim=dim, **core_kwargs)
        d_m = dim * self.mamba.pool_len + in_chs
        self.conv_ffn = ConvFFN(in_ch=d_m, hidden_ch=hidden_ch, out_ch=out_ch, drop=drop)

    def forward(self, x: torch.Tensor, boundary_prob: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.mamba(x, boundary_prob=boundary_prob)
        return self.conv_ffn(x)
