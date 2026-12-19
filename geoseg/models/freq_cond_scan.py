"""Frequency-conditioned selective scan cues (thesis Chapter 2).

This is NOT a second frequency-axis / spatial-axis Mamba, and it is not
EGSS with a swapped cue.  Optical features yield a local spectrum field
that rescales the *existing* selective parameters of one spatial scan:

1. Direction-aligned multiplicative write gates on B (row scans see
   horizontal spectral energy, column scans see vertical).
2. Low-frequency read gates on C, suppressed where mid/high texture
   dominates, so context readout and texture write do not fire together.
3. Interior spectral-jump write: texture changed without a Chapter-1
   semantic-boundary crossing still increases B.

Additive Linear(cue)→d_state (EGSS) and 4-direction output mixing
(FS²M-Net) are ablation controls, not the contribution.
Cue extraction uses overlapping-window rFFT energy only: no phase PE,
no iFFT reconstruction branch, no frequency-band SSM.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _radial_frequency_grid(kh: int, kw: int, device, dtype) -> torch.Tensor:
    """Normalized radial frequency in [0, 1] for an rFFT2 grid of size kh x (kw//2+1)."""
    fy = torch.fft.fftfreq(kh, device=device, dtype=dtype).view(kh, 1)
    fx = torch.fft.rfftfreq(kw, device=device, dtype=dtype).view(1, -1)
    radius = torch.sqrt(fx * fx + fy * fy)
    return (radius / (radius.max().clamp_min(1e-6))).clamp(0.0, 1.0)


def _axis_masks(kh: int, kw: int, device, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    fy = torch.fft.fftfreq(kh, device=device, dtype=dtype).abs().view(kh, 1)
    fx = torch.fft.rfftfreq(kw, device=device, dtype=dtype).abs().view(1, -1)
    horiz = (fx >= fy).to(dtype)
    vert = 1.0 - horiz
    return horiz, vert


class LocalSpectrumCue(nn.Module):
    """Overlapping-window rFFT → aligned E_lo / E_mid / E_hi / flatness / orientation.

    Adaptive radial cuts follow AFENet's *idea* (content-dependent split) but
    only produce scalar energy ratios — they do not run a frequency expert net.

    Args:
        in_ch: input feature channels.
        proj_ch: channels after 1x1 compression (keeps FFT cheap).
        window_size: local STFT window.
        stride: hop size; 4 with window 8 is 50% overlap.
        cue_mode: ``local`` (spatially indexed) or ``global`` (broadcast, ablation).
        use_flatness: if True, also emit spectral flatness in [0, 1].
    """

    def __init__(
        self,
        in_ch: int,
        proj_ch: int = 16,
        window_size: int = 8,
        stride: int = 4,
        cue_mode: str = 'local',
        use_flatness: bool = True,
        cut_mode: str = 'fixed',
    ):
        super().__init__()
        if window_size < 4 or stride < 1:
            raise ValueError('window_size >= 4 and stride >= 1 required')
        if cut_mode not in ('fixed', 'adaptive'):
            raise ValueError(f'unknown cut_mode: {cut_mode}')
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.cue_mode = str(cue_mode)
        self.use_flatness = bool(use_flatness)
        self.cut_mode = str(cut_mode)
        self.proj = nn.Conv2d(in_ch, proj_ch, kernel_size=1, bias=False)
        self.out_ch = 5 if self.use_flatness else 4  # lo, mid, hi, ori_h[, flat]

    def _band_cuts(self, power: torch.Tensor, radius: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cut_mode == 'fixed':
            ref = power[..., :1, :1]
            r1 = torch.full_like(ref, 0.25)
            r2 = torch.full_like(ref, 0.50)
            return r1, r2
        return self._adaptive_cuts(power, radius)

    def _adaptive_cuts(self, power: torch.Tensor, radius: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-sample radii enclosing ~33% / ~66% of spectral energy."""
        b, n, _, _ = power.shape
        rad = radius.reshape(-1)
        p = power.reshape(b, n, -1)
        order = torch.argsort(rad)
        p_sorted = p.index_select(-1, order)
        cdf = p_sorted.cumsum(dim=-1)
        cdf = cdf / cdf[..., -1:].clamp_min(1e-8)
        r_sorted = rad.index_select(0, order)
        cdf_s = cdf.mean(dim=1)
        idx1 = (cdf_s - 0.33).abs().argmin(dim=-1)
        idx2 = (cdf_s - 0.66).abs().argmin(dim=-1)
        r1 = r_sorted[idx1].view(b, 1, 1, 1)
        r2 = r_sorted[idx2].view(b, 1, 1, 1)
        r2 = torch.maximum(r2, r1 + 0.05)
        return r1.clamp(0.05, 0.7), r2.clamp(0.15, 0.95)

    def _stats_from_power(
        self,
        power: torch.Tensor,
        radius: torch.Tensor,
        horiz: torch.Tensor,
        vert: torch.Tensor,
    ) -> torch.Tensor:
        """power: B, N, Fh, Fw (already averaged over channels)."""
        r1, r2 = self._band_cuts(power, radius)
        rad = radius.view(1, 1, *radius.shape)
        m_lo = (rad <= r1).to(power.dtype)
        m_mid = ((rad > r1) & (rad <= r2)).to(power.dtype)
        m_hi = (rad > r2).to(power.dtype)
        e_lo = (power * m_lo).sum(dim=(-2, -1))
        e_mid = (power * m_mid).sum(dim=(-2, -1))
        e_hi = (power * m_hi).sum(dim=(-2, -1))
        tot = (e_lo + e_mid + e_hi).clamp_min(1e-8)
        e_lo, e_mid, e_hi = e_lo / tot, e_mid / tot, e_hi / tot
        e_h = (power * horiz.view(1, 1, *horiz.shape)).sum(dim=(-2, -1))
        e_v = (power * vert.view(1, 1, *vert.shape)).sum(dim=(-2, -1))
        ori_h = e_h / (e_h + e_v).clamp_min(1e-8)
        parts = [e_lo, e_mid, e_hi, ori_h]
        if self.use_flatness:
            # Spectral flatness: high in shadow / gray flats.
            log_p = (power.clamp_min(1e-12).log().mean(dim=(-2, -1)))
            arith = power.mean(dim=(-2, -1)).clamp_min(1e-12)
            flat = torch.exp(log_p) / arith
            parts.append(flat.clamp(0.0, 1.0))
        return torch.stack(parts, dim=1)  # B, S, N

    def _global_cues(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        spec = torch.fft.rfft2(x, dim=(-2, -1), norm='ortho')
        power = spec.abs().pow(2).mean(dim=1, keepdim=True)  # B,1,H,Fw
        radius = _radial_frequency_grid(h, w, x.device, x.dtype)
        horiz, vert = _axis_masks(h, w, x.device, x.dtype)
        stats = self._stats_from_power(power, radius, horiz, vert)  # B,S,1
        return stats.view(b, stats.shape[1], 1, 1).expand(-1, -1, h, w).contiguous()

    def _local_cues(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if min(h, w) < self.window_size:
            return self._global_cues(x)
        k, s = self.window_size, self.stride
        pad_h = (s - h % s) % s
        pad_w = (s - w % s) % s
        # extra pad so last window is full
        extra_h = max(0, k - s - pad_h) if h + pad_h < k else 0
        extra_w = max(0, k - s - pad_w) if w + pad_w < k else 0
        x_pad = F.pad(x, (0, pad_w + extra_w, 0, pad_h + extra_h), mode='reflect')
        _, _, hp, wp = x_pad.shape
        patches = F.unfold(x_pad, kernel_size=k, stride=s)  # B, C*k*k, N
        n = patches.shape[-1]
        gh, gw = (hp - k) // s + 1, (wp - k) // s + 1
        patches = patches.view(b, c, k, k, n).permute(0, 4, 1, 2, 3).reshape(b * n, c, k, k)
        spec = torch.fft.rfft2(patches, dim=(-2, -1), norm='ortho')
        power = spec.abs().pow(2).mean(dim=1).view(b, n, k, spec.shape[-1])
        radius = _radial_frequency_grid(k, k, x.device, x.dtype)
        horiz, vert = _axis_masks(k, k, x.device, x.dtype)
        stats = self._stats_from_power(power, radius, horiz, vert)  # B, S, N
        stats = stats.view(b, stats.shape[1], gh, gw)
        stats = F.interpolate(stats, size=(h, w), mode='bilinear', align_corners=False)
        return stats

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.proj(x)
        if self.cue_mode == 'global':
            stats = self._global_cues(x)
        else:
            stats = self._local_cues(x)
        e_lo, e_mid, e_hi, ori_h = stats[:, 0:1], stats[:, 1:2], stats[:, 2:3], stats[:, 3:4]
        flat = stats[:, 4:5] if self.use_flatness and stats.shape[1] > 4 else torch.zeros_like(e_lo)
        return {
            'e_lo': e_lo,
            'e_mid': e_mid,
            'e_hi': e_hi,
            'ori_h': ori_h,
            'ori_v': 1.0 - ori_h,
            'flatness': flat,
        }


class FrequencyParamHead(nn.Module):
    """EGSS-isomorphic ablation: project cue into d_state and ADD to B/C."""

    def __init__(self, d_state: int, mod_b: bool = True, mod_c: bool = True):
        super().__init__()
        self.mod_b = bool(mod_b)
        self.mod_c = bool(mod_c)
        # mid+hi+flatness → B ; lo → C
        self.proj_b = nn.Conv2d(3, d_state, 1, bias=True) if self.mod_b else None
        self.proj_c = nn.Conv2d(1, d_state, 1, bias=True) if self.mod_c else None
        self.gamma_b = nn.Parameter(torch.zeros(1)) if self.mod_b else None
        self.gamma_c = nn.Parameter(torch.zeros(1)) if self.mod_c else None
        for proj in (self.proj_b, self.proj_c):
            if proj is not None:
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)

    def forward(self, cues: Dict[str, torch.Tensor]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        d_b = d_c = None
        if self.proj_b is not None:
            write_gate = (1.0 - cues['flatness']).clamp(0.0, 1.0)
            raw = torch.cat([cues['e_mid'], cues['e_hi'], write_gate], dim=1)
            d_b = self.gamma_b * self.proj_b(raw)
        if self.proj_c is not None:
            d_c = self.gamma_c * self.proj_c(cues['e_lo'])
        return d_b, d_c


class SpectrumGateHead(nn.Module):
    """Scalar spatial gates on the *already computed* B/C, not a new write vector.

    EGSS / the previous FCSS head inject ``Linear(cue)→d_state`` into B/C.
    That copies an external modality into the state basis.  Here frequency only
    rescales how much the current token may write or read:

        B ← B ⊙ (1 + g_write),   C ← C ⊙ (1 + g_read)

    ``g_write`` is aligned to the scan axis (row scans see ``ori_h``, column
    scans see ``ori_v``), so orientation conditions *selectivity*, not a
    post-hoc mixture of four output maps (FS²M-Net-style).
    """

    ROW_MODES = ('forward', 'reverse')

    def __init__(
        self,
        mod_b: bool = True,
        mod_c: bool = True,
        use_jump: bool = True,
        use_dir_write: bool = True,
        read_suppress: bool = True,
    ):
        super().__init__()
        self.use_dir_write = bool(use_dir_write)
        self.read_suppress = bool(read_suppress)
        self.gamma_b = nn.Parameter(torch.zeros(1)) if mod_b else None
        self.gamma_c = nn.Parameter(torch.zeros(1)) if mod_c else None
        self.gamma_jump = nn.Parameter(torch.zeros(1)) if use_jump else None

    def texture(self, cues: Dict[str, torch.Tensor]) -> torch.Tensor:
        tex = cues['e_mid'] + cues['e_hi']
        return tex * (1.0 - cues['flatness']).clamp(0.0, 1.0)

    def write_gate(
        self,
        cues: Dict[str, torch.Tensor],
        mode: str,
        jump: Optional[torch.Tensor] = None,
        interior: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if self.gamma_b is None and self.gamma_jump is None:
            return None
        tex = self.texture(cues)
        if self.use_dir_write:
            ori = cues['ori_h'] if mode in self.ROW_MODES else cues['ori_v']
            base = tex * ori
        else:
            base = tex
        g = tex.new_zeros(tex.shape)
        if self.gamma_b is not None:
            g = g + self.gamma_b * base
        if self.gamma_jump is not None and jump is not None:
            j = jump
            if interior is not None:
                j = j * interior
            g = g + self.gamma_jump * j
        return g

    def read_gate(self, cues: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
        if self.gamma_c is None:
            return None
        lo = cues['e_lo']
        if self.read_suppress:
            tex = (cues['e_mid'] + cues['e_hi']).clamp(0.0, 1.0)
            lo = lo * (1.0 - tex)
        return self.gamma_c * lo


class ScanSteerHead(nn.Module):
    """Ablation only: local orientation → 4-direction *output* mix (FS²M-like).

    The main FCSS model does not use this.  Direction enters B-gates instead.
    """

    def __init__(self):
        super().__init__()
        self.gamma_dir = nn.Parameter(torch.zeros(1))

    def forward(self, cues: Dict[str, torch.Tensor]) -> torch.Tensor:
        ori_h = cues['ori_h']
        ori_v = cues['ori_v']
        # SS2D order: forward, reverse, col_major, col_major_rev
        logits = torch.cat([ori_h, ori_h, ori_v, ori_v], dim=1) * self.gamma_dir
        return torch.softmax(logits, dim=1)


class SpectralJumpHead(nn.Module):
    """Boost B on adjacent-step spectrum change (interior texture jump)."""

    def __init__(self, d_state: int):
        super().__init__()
        self.proj = nn.Conv2d(1, d_state, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.gamma_jump = nn.Parameter(torch.zeros(1))

    def map_jump(self, cues: Dict[str, torch.Tensor]) -> torch.Tensor:
        spec = torch.cat([cues['e_lo'], cues['e_mid'], cues['e_hi']], dim=1)
        return spec  # B,3,H,W ; jump computed along a scan later

    def project(self, jump_map: torch.Tensor, interior: Optional[torch.Tensor] = None) -> torch.Tensor:
        if interior is not None:
            jump_map = jump_map * interior
        return self.gamma_jump * self.proj(jump_map)


class FeatureInjectHead(nn.Module):
    """Ablation: same cue added to features (FS2M-Net-style) instead of B/C."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Conv2d(4, d_model, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, feat: torch.Tensor, cues: Dict[str, torch.Tensor]) -> torch.Tensor:
        raw = torch.cat([cues['e_lo'], cues['e_mid'], cues['e_hi'], cues['ori_h']], dim=1)
        return feat + self.alpha * self.proj(raw)


class FreqSplitControl(nn.Module):
    """Lightweight FFDMamba-style high/low split for *ablation only*, not a contribution.

    Low-pass residual stays on the Mamba input; high-pass is a depthwise skip
    that never enters the scan.  This is a literature control, not FCSS.
    """

    def __init__(self, channels: int, radius: float = 0.35):
        super().__init__()
        self.radius = float(radius)
        self.high_mix = nn.Conv2d(channels, channels, 1, bias=True)
        nn.init.zeros_(self.high_mix.weight)
        nn.init.zeros_(self.high_mix.bias)
        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        spec = torch.fft.rfft2(x, dim=(-2, -1), norm='ortho')
        radius = _radial_frequency_grid(h, w, x.device, x.dtype)
        low_m = (radius <= self.radius).to(spec.dtype).view(1, 1, h, spec.shape[-1])
        low = torch.fft.irfft2(spec * low_m, s=(h, w), norm='ortho')
        high = x - low
        return low, x + self.beta * self.high_mix(high)


try:
    from mamba_ssm import Mamba as _FreqMamba
except ImportError:  # pragma: no cover
    _FreqMamba = None


def _unfold_windows(x: torch.Tensor, window_size: int, stride: int):
    """Pad-reflect and unfold to (B*N, C, K, K) plus grid size and original H,W."""
    b, c, h, w = x.shape
    k, s = window_size, stride
    pad_h = (s - h % s) % s
    pad_w = (s - w % s) % s
    extra_h = max(0, k - s - pad_h) if h + pad_h < k else 0
    extra_w = max(0, k - s - pad_w) if w + pad_w < k else 0
    x_pad = F.pad(x, (0, pad_w + extra_w, 0, pad_h + extra_h), mode='reflect')
    _, _, hp, wp = x_pad.shape
    patches = F.unfold(x_pad, kernel_size=k, stride=s)
    n = patches.shape[-1]
    gh, gw = (hp - k) // s + 1, (wp - k) // s + 1
    patches = patches.view(b, c, k, k, n).permute(0, 4, 1, 2, 3).reshape(b * n, c, k, k)
    return patches, b, n, gh, gw, h, w


class RadialCrossScaleFusion(nn.Module):
    """Radial-gated fusion of aligned multi-window spectra (RCSF).

    LFPP's Linear(Kc→C) mixes 8×8 and 16×16 with the *same* weights at every
    radial bin.  Vegetation texture is not uniform along frequency: canopy
    grain lives at low radius (coarse window), grass speckle at high radius
    (fine window).  This block assigns each window an RBF expert on the
    radial axis, then adds a *zero-init* Linear residual so leftover
    interactions can appear without moving the start point.

    Ablation: ``fuse_mode='linear'`` in ``LocalFrequencyPyramid`` restores concat+Linear.
    """

    def __init__(self, channels: int, n_scales: int):
        super().__init__()
        if n_scales < 2:
            raise ValueError('RCSF needs at least two window scales')
        self.n_scales = int(n_scales)
        if n_scales == 2:
            centers = torch.tensor([0.82, 0.18])
        else:
            centers = torch.linspace(1.0, 0.0, n_scales)
        self.centers = nn.Parameter(centers)
        self.log_sharp = nn.Parameter(torch.full((n_scales,), 2.0))
        self.residual = nn.Linear(channels * n_scales, channels, bias=True)
        self.reset_init()

    def reset_init(self):
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, seqs):
        f = seqs[0].shape[1]
        r = torch.linspace(0.0, 1.0, f, device=seqs[0].device, dtype=seqs[0].dtype)
        r = r.view(1, f, 1)
        sharp = self.log_sharp.exp().clamp(0.5, 30.0).view(1, 1, -1)
        centers = self.centers.clamp(0.0, 1.0).view(1, 1, -1)
        weight = torch.softmax(-sharp * (r - centers).pow(2), dim=-1)
        stacked = torch.stack(seqs, dim=-1)
        mixed = (stacked * weight.unsqueeze(2)).sum(dim=-1)
        return mixed + self.residual(torch.cat(seqs, dim=-1))


class LocalFrequencyPyramid(nn.Module):
    """Multi-scale local spectrum pooling (LFPP).

    Same role as PPM / ASPP in remote-sensing decoders, but the pyramid is
    over STFT window sizes rather than spatial pooling grids.  Fine windows
    keep grass speckle; coarser windows keep canopy grain.  Scales are
    aligned on a shared radial-frequency length and spatial grid, then fused
    by ``RadialCrossScaleFusion`` (default) or concat+Linear.
    """

    def __init__(self, channels: int, windows=(8, 16), stride: int = 4, fuse_mode: str = 'radial'):
        super().__init__()
        wins = tuple(int(w) for w in windows)
        if len(wins) < 1:
            raise ValueError('windows must be non-empty')
        if fuse_mode not in ('radial', 'linear'):
            raise ValueError(f'unknown fuse_mode: {fuse_mode}')
        self.windows = wins
        self.stride = int(stride)
        self.channels = channels
        self.fuse_mode = fuse_mode
        if len(wins) <= 1:
            self.fuse = None
        elif fuse_mode == 'radial':
            self.fuse = RadialCrossScaleFusion(channels, len(wins))
        else:
            self.fuse = nn.Linear(channels * len(wins), channels, bias=True)
        self._radial_index = None
        self._radial_key = None

    def _radial_order(self, height: int, width_spatial: int, device) -> torch.Tensor:
        key = (height, width_spatial, str(device))
        if self._radial_index is not None and self._radial_key == key:
            return self._radial_index
        radius = _radial_frequency_grid(height, width_spatial, device, torch.float32)
        order = torch.argsort(radius.reshape(-1))
        self._radial_index = order
        self._radial_key = key
        return order

    def _scale_seq(self, feat: torch.Tensor, window_size: int):
        patches, b, n, gh, gw, _, _ = _unfold_windows(feat, window_size, self.stride)
        mag = torch.fft.rfft2(patches, dim=(-2, -1), norm='ortho').abs()
        bn, ch, kh, _ = mag.shape
        order = self._radial_order(kh, kh, mag.device)
        seq = mag.reshape(bn, ch, -1).index_select(-1, order.to(mag.device))
        seq = seq.transpose(1, 2).contiguous()
        return seq, b, gh, gw

    @staticmethod
    def _interp_freq(seq: torch.Tensor, f_ref: int) -> torch.Tensor:
        if seq.shape[1] == f_ref:
            return seq
        aligned = F.interpolate(
            seq.transpose(1, 2), size=f_ref, mode='linear', align_corners=False)
        return aligned.transpose(1, 2).contiguous()

    @staticmethod
    def _align_grid(seq, b, gh, gw, gh_ref, gw_ref):
        n, f, c = seq.shape
        mapped = seq.view(b, gh, gw, f, c).permute(0, 4, 3, 1, 2).contiguous()
        if (gh, gw) == (gh_ref, gw_ref):
            return mapped.permute(0, 3, 4, 2, 1).reshape(b * gh_ref * gw_ref, f, c)
        packed = mapped.reshape(b, c * f, gh, gw)
        packed = F.interpolate(packed, size=(gh_ref, gw_ref), mode='bilinear', align_corners=False)
        mapped = packed.view(b, c, f, gh_ref, gw_ref)
        return mapped.permute(0, 3, 4, 2, 1).reshape(b * gh_ref * gw_ref, f, c)

    def forward(self, feat: torch.Tensor):
        ref_seq, b, gh_ref, gw_ref = self._scale_seq(feat, self.windows[0])
        f_ref = ref_seq.shape[1]
        seqs = [ref_seq]
        for k in self.windows[1:]:
            seq, _, gh, gw = self._scale_seq(feat, k)
            seq = self._interp_freq(seq, f_ref)
            seqs.append(self._align_grid(seq, b, gh, gw, gh_ref, gw_ref))
        if self.fuse is None:
            fused = seqs[0]
        elif self.fuse_mode == 'radial':
            fused = self.fuse(seqs)
        else:
            fused = self.fuse(torch.cat(seqs, dim=-1))
        h0, w0 = feat.shape[-2], feat.shape[-1]
        n = gh_ref * gw_ref
        return fused, b, n, gh_ref, gw_ref, h0, w0


class LocalFrequencyMamba(nn.Module):
    """Improved frequency-axis Mamba (thesis Chapter 2 main module).

    Sequence is radial-ordered magnitude (low → high).  Readout uses the
    hierarchical SSM states (end of lo / lo+mid / all), not a mean over
    frequency — that would throw away the ordered accumulation.

    ``scope='local'`` (default) vs ``'global'`` (FBSNet-style control).
    ``interior_gate`` multiplies the residual by (1 - boundary).
    ``alpha = 0`` → identity.
    """

    def __init__(
        self,
        in_ch: int,
        proj_ch: int = 32,
        window_size: int = 8,
        stride: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        readout: str = 'hier',
        scope: str = 'local',
        interior_gate: bool = True,
        pyramid_windows=(8, 16),
        fuse_mode: str = 'radial',
    ):
        super().__init__()
        if _FreqMamba is None:
            raise ImportError('mamba_ssm is required for LocalFrequencyMamba')
        if readout not in ('hier', 'last', 'mean'):
            raise ValueError(f'unknown readout: {readout}')
        if scope not in ('local', 'global'):
            raise ValueError(f'unknown scope: {scope}')
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.readout = readout
        self.scope = scope
        self.interior_gate = bool(interior_gate)
        self.proj_ch = proj_ch
        self.proj_in = nn.Conv2d(in_ch, proj_ch, kernel_size=1, bias=False)
        wins = tuple(int(w) for w in pyramid_windows) if pyramid_windows else (self.window_size,)
        if self.window_size not in wins:
            wins = (self.window_size,) + wins
        self.pyramid = (
            LocalFrequencyPyramid(proj_ch, windows=wins, stride=stride, fuse_mode=fuse_mode)
            if len(wins) > 1 else None
        )
        self.mamba = _FreqMamba(
            d_model=proj_ch, d_state=d_state, d_conv=d_conv, expand=expand,
        )
        fuse_in = 3 * proj_ch if readout == 'hier' else proj_ch
        self.hier_fuse = nn.Linear(fuse_in, proj_ch, bias=True) if readout == 'hier' else None
        self.proj_out = nn.Conv2d(proj_ch, in_ch, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)
        self.alpha = nn.Parameter(torch.zeros(1))
        self._radial_index = None
        self._radial_key = None
        self.reset_init()

    def reset_init(self):
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)
        with torch.no_grad():
            self.alpha.zero_()
        fuse = getattr(self.pyramid, 'fuse', None)
        if isinstance(fuse, RadialCrossScaleFusion):
            fuse.reset_init()

    def _radial_order(self, height: int, width_spatial: int, device) -> torch.Tensor:
        key = (height, width_spatial, str(device))
        if self._radial_index is not None and self._radial_key == key:
            return self._radial_index
        radius = _radial_frequency_grid(height, width_spatial, device, torch.float32)
        order = torch.argsort(radius.reshape(-1))
        self._radial_index = order
        self._radial_key = key
        return order

    def _readout(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (N, F, C) low→high after frequency-axis Mamba → (N, C)."""
        if self.readout == 'mean':
            return seq.mean(dim=1)
        if self.readout == 'last':
            return seq[:, -1]
        f = seq.shape[1]
        i1 = max(1, f // 3)
        i2 = max(i1 + 1, (2 * f) // 3)
        lo = seq[:, i1 - 1]
        mid = seq[:, min(i2, f) - 1]
        hi = seq[:, -1]
        return self.hier_fuse(torch.cat([lo, mid, hi], dim=-1))

    def _gate_residual(self, delta: torch.Tensor, boundary_prob: Optional[torch.Tensor]) -> torch.Tensor:
        if (not self.interior_gate) or boundary_prob is None:
            return delta
        bp = boundary_prob
        if bp.shape[-2:] != delta.shape[-2:]:
            bp = F.interpolate(bp, size=delta.shape[-2:], mode='bilinear', align_corners=False)
        if bp.shape[1] != 1:
            bp = bp.mean(dim=1, keepdim=True)
        return delta * (1.0 - bp).clamp(0.0, 1.0)

    def _forward_local(self, feat: torch.Tensor) -> torch.Tensor:
        if self.pyramid is not None:
            seq, b, n, gh, gw, h0, w0 = self.pyramid(feat)
            desc = self._readout(self.mamba(seq))
            desc = desc.view(b, n, self.proj_ch).transpose(1, 2).reshape(b, self.proj_ch, gh, gw)
            return F.interpolate(desc, size=(h0, w0), mode='bilinear', align_corners=False)
        patches, b, n, gh, gw, h0, w0 = _unfold_windows(feat, self.window_size, self.stride)
        spec = torch.fft.rfft2(patches, dim=(-2, -1), norm='ortho')
        mag = spec.abs()
        bn, ch, kh, fw = mag.shape
        order = self._radial_order(kh, kh, mag.device)
        seq = mag.reshape(bn, ch, -1).index_select(-1, order.to(mag.device))
        seq = seq.transpose(1, 2).contiguous()
        desc = self._readout(self.mamba(seq))
        desc = desc.view(b, n, ch).transpose(1, 2).reshape(b, ch, gh, gw)
        return F.interpolate(desc, size=(h0, w0), mode='bilinear', align_corners=False)

    def _forward_global(self, feat: torch.Tensor) -> torch.Tensor:
        b, ch, h, w = feat.shape
        spec = torch.fft.rfft2(feat, dim=(-2, -1), norm='ortho')
        mag = spec.abs()
        order = self._radial_order(h, w, mag.device)
        seq = mag.reshape(b, ch, -1).index_select(-1, order.to(mag.device))
        seq = seq.transpose(1, 2).contiguous()
        desc = self._readout(self.mamba(seq))
        return desc.view(b, ch, 1, 1).expand(-1, -1, h, w).contiguous()

    def forward(self, x: torch.Tensor, boundary_prob: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat = self.proj_in(x)
        if self.scope == 'global':
            desc = self._forward_global(feat)
        else:
            k_max = max(self.pyramid.windows) if self.pyramid is not None else self.window_size
            if min(x.shape[-2], x.shape[-1]) < k_max:
                return x
            desc = self._forward_local(feat)
        delta = self._gate_residual(self.proj_out(desc), boundary_prob)
        return x + self.alpha * delta


def spectrum_jump_along_scan(spec: torch.Tensor, mode: str, h: int, w: int) -> torch.Tensor:
    """Adjacent L2 jump of (lo,mid,hi) along a scan. spec: B,3,H,W → B,1,H,W in scan order restored."""
    from geoseg.models.egss_mamba import _scan_flips, _scan_unflip

    b = spec.shape[0]
    seq = spec.flatten(2).transpose(1, 2)  # B,L,3
    flipped, tag = _scan_flips(seq, h, w, mode)
    prev = F.pad(flipped[:, :-1], (0, 0, 1, 0))
    jump = (flipped - prev).pow(2).sum(dim=-1, keepdim=True).sqrt()  # B,L,1
    jump = _scan_unflip(jump, h, w, tag)
    return jump.transpose(1, 2).reshape(b, 1, h, w)


def cues_to_seq(cues_2d: torch.Tensor) -> torch.Tensor:
    """B,C,H,W → B,L,C."""
    return cues_2d.flatten(2).transpose(1, 2).contiguous()
