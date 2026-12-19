"""Elevation-Guided Selective Scan (EGSS / DEGS-v2) — Line B, independent from ndsm_fusion.

EGSS-v2 (DEGS): decoupled geometric priors modulate Delta/B/C; optional geometry-conditioned
4-direction scan fusion via GeoDirRouter.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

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


def _conv_gn(in_ch: int, out_ch: int) -> nn.Sequential:
    g = min(8, out_ch)
    while out_ch % g != 0 and g > 1:
        g -= 1
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(g, out_ch),
        nn.GELU(),
    )


def lowpass(x: torch.Tensor, scale: int = 4) -> torch.Tensor:
    if scale <= 1:
        return x
    h, w = x.shape[-2:]
    yh, yw = max(1, h // scale), max(1, w // scale)
    y = F.interpolate(x, size=(yh, yw), mode='bilinear', align_corners=False)
    return F.interpolate(y, size=(h, w), mode='bilinear', align_corners=False)


def build_elevation_gate(ndsm: torch.Tensor, low: float = 0.05, high: float = 0.85) -> torch.Tensor:
    h = ndsm[:, 0] if ndsm.shape[1] == 1 else ndsm[:, 0]
    return torch.sigmoid(20 * (h - low)) * torch.sigmoid(20 * (high - h))


def _sobel_grad(h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kx = h.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
    ky = h.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3)
    gx = F.conv2d(h, kx, padding=1)
    gy = F.conv2d(h, ky, padding=1)
    grad = torch.sqrt(gx * gx + gy * gy + 1e-6)
    return gx, gy, grad


class EgssHeightEncoder(nn.Module):
    """Legacy mixed-cue encoder (EGSS-v1 compatibility)."""

    def __init__(self, out_ch: int = 32):
        super().__init__()
        self.stem = _conv_gn(3, out_ch)
        self.body = nn.Sequential(_conv_gn(out_ch, out_ch), _conv_gn(out_ch, out_ch))

    @staticmethod
    def build_height_cues(ndsm: torch.Tensor, cue_mode: str = 'all') -> torch.Tensor:
        h = ndsm
        _, _, grad = _sobel_grad(h)
        local_std = F.avg_pool2d(h * h, 5, stride=1, padding=2) - F.avg_pool2d(h, 5, stride=1, padding=2).pow(2)
        local_std = torch.sqrt(local_std.clamp_min(0.0) + 1e-6)
        z = torch.zeros_like(h)
        if cue_mode == 'h_only':
            return torch.cat([h, z, z], dim=1)
        if cue_mode == 'grad_only':
            return torch.cat([z, grad, z], dim=1)
        if cue_mode == 'h_grad':
            return torch.cat([h, grad, z], dim=1)
        return torch.cat([h, grad, local_std], dim=1)

    def forward(self, ndsm: torch.Tensor, cue_mode: str = 'all') -> torch.Tensor:
        return self.body(self.stem(self.build_height_cues(ndsm, cue_mode=cue_mode)))


class GeometricPriorBank(nn.Module):
    """Explicit geometric priors P_L / P_G / P_R / orientation for DEGS."""

    def __init__(self, out_ch: int = 32, lowpass_scale: int = 4):
        super().__init__()
        self.lowpass_scale = lowpass_scale
        # dedicated light encoders per prior stream
        self.enc_L = nn.Sequential(_conv_gn(1, out_ch), _conv_gn(out_ch, out_ch))
        self.enc_G = nn.Sequential(_conv_gn(1, out_ch), _conv_gn(out_ch, out_ch))
        self.enc_R = nn.Sequential(_conv_gn(1, out_ch), _conv_gn(out_ch, out_ch))
        self.dir_stem = _conv_gn(3, out_ch)  # grad, cos, sin

    def forward(self, ndsm: torch.Tensor):
        if ndsm.dim() == 3:
            ndsm = ndsm.unsqueeze(1)
        h = ndsm
        p_l = lowpass(h, self.lowpass_scale)
        p_r = torch.abs(h - p_l)
        gx, gy, p_g = _sobel_grad(h)
        ang = torch.atan2(gy, gx + 1e-6)
        ori_c, ori_s = torch.cos(ang), torch.sin(ang)

        e_l = self.enc_L(p_l)
        e_g = self.enc_G(p_g)
        e_r = self.enc_R(p_r)
        e_dir = self.dir_stem(torch.cat([p_g, ori_c, ori_s], dim=1))
        priors = {
            'P_L': p_l, 'P_G': p_g, 'P_R': p_r,
            'ori_c': ori_c, 'ori_s': ori_s,
        }
        return e_l, e_g, e_r, e_dir, priors


class ElevationParamHead(nn.Module):
    """Legacy EGSS-v1: shared feature -> B/C residuals."""

    def __init__(self, elev_ch: int = 32, d_state: int = 16, mod_b: bool = True, mod_c: bool = True):
        super().__init__()
        self.mod_b = mod_b
        self.mod_c = mod_c
        self.proj_B = nn.Linear(elev_ch, d_state, bias=True) if mod_b else None
        self.proj_C = nn.Linear(elev_ch, d_state, bias=True) if mod_c else None
        if self.proj_B is not None:
            nn.init.zeros_(self.proj_B.weight)
            nn.init.zeros_(self.proj_B.bias)
        if self.proj_C is not None:
            nn.init.zeros_(self.proj_C.weight)
            nn.init.zeros_(self.proj_C.bias)
        self.gamma_B = nn.Parameter(torch.zeros(1)) if mod_b else None
        self.gamma_C = nn.Parameter(torch.zeros(1)) if mod_c else None

    def forward(self, e_seq: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        dB = self.gamma_B * self.proj_B(e_seq) if self.proj_B is not None else None
        dC = self.gamma_C * self.proj_C(e_seq) if self.proj_C is not None else None
        return dB, dC


class DecoupledElevationParamHead(nn.Module):
    """DEGS: P_L->Delta, P_G->B, P_R->C with zero-init residuals."""

    def __init__(
        self,
        elev_ch: int = 32,
        d_state: int = 16,
        dt_rank: int = 16,
        mod_b: bool = True,
        mod_c: bool = True,
        mod_delta: bool = True,
    ):
        super().__init__()
        self.mod_b = mod_b
        self.mod_c = mod_c
        self.mod_delta = mod_delta
        self.proj_delta = nn.Linear(elev_ch, dt_rank, bias=True) if mod_delta else None
        self.proj_B = nn.Linear(elev_ch, d_state, bias=True) if mod_b else None
        self.proj_C = nn.Linear(elev_ch, d_state, bias=True) if mod_c else None
        for proj in (self.proj_delta, self.proj_B, self.proj_C):
            if proj is not None:
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)
        self.gamma_delta = nn.Parameter(torch.zeros(1)) if mod_delta else None
        self.gamma_B = nn.Parameter(torch.zeros(1)) if mod_b else None
        self.gamma_C = nn.Parameter(torch.zeros(1)) if mod_c else None

    def forward(
        self,
        e_l_seq: torch.Tensor,
        e_g_seq: torch.Tensor,
        e_r_seq: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        dDelta = self.gamma_delta * self.proj_delta(e_l_seq) if self.proj_delta is not None else None
        dB = self.gamma_B * self.proj_B(e_g_seq) if self.proj_B is not None else None
        dC = self.gamma_C * self.proj_C(e_r_seq) if self.proj_C is not None else None
        return dDelta, dB, dC


class GeoDirRouter(nn.Module):
    """Soft 4-dir weights from height gradient orientation (row vs col bias)."""

    def __init__(self, feat_ch: int = 32, init_tau: float = 2.0):
        super().__init__()
        self.logits = nn.Conv2d(feat_ch, 4, kernel_size=1, bias=True)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)
        self.log_tau = nn.Parameter(torch.log(torch.tensor(init_tau)))
        # inductive bias strengths
        self.lambda_row = nn.Parameter(torch.tensor(0.5))
        self.lambda_col = nn.Parameter(torch.tensor(0.5))

    def forward(self, e_dir: torch.Tensor, priors: dict) -> torch.Tensor:
        """Returns alpha [B,4,H,W] over (forward, reverse, col_major, col_major_rev)."""
        logits = self.logits(e_dir)
        # normalize orientation magnitudes
        oc = priors['ori_c'].abs()
        os_ = priors['ori_s'].abs()
        pg = priors['P_G']

        def _norm(t):
            tmin = t.amin(dim=(-2, -1), keepdim=True)
            tmax = t.amax(dim=(-2, -1), keepdim=True)
            return (t - tmin) / (tmax - tmin + 1e-6)

        oc, os_, pg = _norm(oc), _norm(os_), _norm(pg)
        # dirs: 0 forward, 1 reverse (row); 2 col, 3 col_rev
        bias = torch.cat(
            [
                self.lambda_row * oc * pg,
                self.lambda_row * oc * pg,
                self.lambda_col * os_ * pg,
                self.lambda_col * os_ * pg,
            ],
            dim=1,
        )
        tau = F.softplus(self.log_tau) + 1e-3
        return torch.softmax((logits + bias) / tau, dim=1)


class ElevationGuidedMamba(nn.Module):
    """Wrap mamba_ssm.Mamba and inject elevation residuals into selective-scan Delta/B/C."""

    def __init__(self, mamba: nn.Module):
        super().__init__()
        if Mamba is None:
            raise ImportError('mamba_ssm is required for ElevationGuidedMamba')
        self.mamba = mamba

    def forward(
        self,
        hidden_states: torch.Tensor,
        elev_dB: Optional[torch.Tensor] = None,
        elev_dC: Optional[torch.Tensor] = None,
        elev_dDelta: Optional[torch.Tensor] = None,
        inference_params=None,
    ) -> torch.Tensor:
        if elev_dB is None and elev_dC is None and elev_dDelta is None:
            return self.mamba(hidden_states, inference_params=inference_params)
        return self._forward_with_elevation(hidden_states, elev_dB, elev_dC, elev_dDelta, inference_params)

    def _forward_with_elevation(
        self,
        hidden_states: torch.Tensor,
        elev_dB: Optional[torch.Tensor],
        elev_dC: Optional[torch.Tensor],
        elev_dDelta: Optional[torch.Tensor],
        inference_params=None,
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
        # elev_dDelta: [B, L, dt_rank] added on dt_rank before dt_proj (+ softplus)
        if elev_dDelta is not None:
            dt = dt + rearrange(elev_dDelta, 'b l r -> (b l) r')
        dt = m.dt_proj.weight @ dt.t()
        dt = rearrange(dt, 'd (b l) -> b d l', l=seqlen)
        B = rearrange(B, '(b l) dstate -> b dstate l', l=seqlen).contiguous()
        C = rearrange(C, '(b l) dstate -> b dstate l', l=seqlen).contiguous()

        if elev_dB is not None:
            B = B + elev_dB.transpose(1, 2).contiguous()
        if elev_dC is not None:
            C = C + elev_dC.transpose(1, 2).contiguous()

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


def _scan_flips(seq: torch.Tensor, h: int, w: int, mode: str) -> Tuple[torch.Tensor, str]:
    """Return flipped sequence and inverse tag for 4-direction SS2D."""
    if mode == 'forward':
        return seq, 'forward'
    if mode == 'reverse':
        return torch.flip(seq, dims=[1]), 'reverse'
    if mode == 'col_major':
        b, _, c = seq.shape
        grid = seq.view(b, h, w, c).permute(0, 2, 1, 3).reshape(b, h * w, c)
        return grid, 'col_major'
    if mode == 'col_major_rev':
        b, _, c = seq.shape
        grid = seq.view(b, h, w, c).permute(0, 2, 1, 3).reshape(b, h * w, c)
        return torch.flip(grid, dims=[1]), 'col_major_rev'
    raise ValueError(mode)


def _scan_unflip(seq: torch.Tensor, h: int, w: int, mode: str) -> torch.Tensor:
    if mode == 'forward':
        return seq
    if mode == 'reverse':
        return torch.flip(seq, dims=[1])
    if mode == 'col_major':
        b, _, c = seq.shape
        return seq.view(b, w, h, c).permute(0, 2, 1, 3).reshape(b, h * w, c)
    if mode == 'col_major_rev':
        b, _, c = seq.shape
        out = torch.flip(seq, dims=[1])
        return out.view(b, w, h, c).permute(0, 2, 1, 3).reshape(b, h * w, c)
    raise ValueError(mode)


class EGSSCore(nn.Module):
    """Elevation encoder + param head + guided Mamba scan (v1 + DEGS-v2)."""

    SCAN_MODES_4 = ('forward', 'reverse', 'col_major', 'col_major_rev')

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        elev_ch: int = 32,
        use_height_gate: bool = True,
        scan_mode: str = 'single',
        mod_b: bool = True,
        mod_c: bool = True,
        cue_mode: str = 'all',
        egss_decouple: bool = False,
        egss_mod_delta: bool = True,
        egss_geo_dir_fuse: bool = False,
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError('mamba_ssm is required for EGSS')
        self.scan_mode = scan_mode
        self.use_height_gate = use_height_gate
        self.cue_mode = cue_mode
        self.d_state = d_state
        self.egss_decouple = egss_decouple
        self.egss_mod_delta = egss_mod_delta and egss_decouple
        self.egss_geo_dir_fuse = egss_geo_dir_fuse

        self.mamba = ElevationGuidedMamba(
            Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, use_fast_path=True)
        )
        dt_rank = self.mamba.mamba.dt_rank

        if egss_decouple:
            self.prior_bank = GeometricPriorBank(out_ch=elev_ch)
            self.param_head = DecoupledElevationParamHead(
                elev_ch=elev_ch,
                d_state=d_state,
                dt_rank=dt_rank,
                mod_b=mod_b,
                mod_c=mod_c,
                mod_delta=self.egss_mod_delta,
            )
            self.elev_encoder = None
            self.legacy_param_head = None
        else:
            self.prior_bank = None
            self.elev_encoder = EgssHeightEncoder(out_ch=elev_ch)
            self.param_head = None
            self.legacy_param_head = ElevationParamHead(
                elev_ch=elev_ch, d_state=d_state, mod_b=mod_b, mod_c=mod_c
            )

        if scan_mode == 'ss2d_4dir':
            self.dir_fuse = nn.Linear(d_model, d_model, bias=False)
            nn.init.eye_(self.dir_fuse.weight)
            self.geo_dir_router = GeoDirRouter(feat_ch=elev_ch) if egss_geo_dir_fuse else None
        else:
            self.dir_fuse = None
            self.geo_dir_router = None

    def _elev_modifiers(
        self, ndsm: torch.Tensor, h: int, w: int
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[dict]]:
        """Returns dDelta, dB, dC [B,L,*], optional dir_alpha [B,4,H,W], priors."""
        ndsm_hw = F.interpolate(ndsm, size=(h, w), mode='bilinear', align_corners=False) if ndsm.shape[-2:] != (h, w) else ndsm
        if ndsm_hw.dim() == 3:
            ndsm_hw = ndsm_hw.unsqueeze(1)

        dir_alpha = None
        priors = None
        if self.egss_decouple:
            e_l, e_g, e_r, e_dir, priors = self.prior_bank(ndsm_hw)
            e_l_seq = e_l.flatten(2).transpose(1, 2)
            e_g_seq = e_g.flatten(2).transpose(1, 2)
            e_r_seq = e_r.flatten(2).transpose(1, 2)
            dDelta, dB, dC = self.param_head(e_l_seq, e_g_seq, e_r_seq)
            if self.geo_dir_router is not None:
                dir_alpha = self.geo_dir_router(e_dir, priors)
        else:
            e2d = self.elev_encoder(ndsm_hw, cue_mode=self.cue_mode)
            e_seq = e2d.flatten(2).transpose(1, 2)
            dB, dC = self.legacy_param_head(e_seq)
            dDelta = None

        if self.use_height_gate:
            gate = build_elevation_gate(ndsm_hw).flatten(1).unsqueeze(-1)
            if dDelta is not None:
                dDelta = dDelta * gate
            if dB is not None:
                dB = dB * gate
            if dC is not None:
                dC = dC * gate
        return dDelta, dB, dC, dir_alpha, priors

    def forward_single(self, seq: torch.Tensor, ndsm: Optional[torch.Tensor]) -> torch.Tensor:
        if ndsm is None:
            return self.mamba.mamba(seq)
        b, l, _ = seq.shape
        h = w = int(math.sqrt(l))
        dDelta, dB, dC, _, _ = self._elev_modifiers(ndsm, h, w)
        if self._modifiers_are_zero(dDelta, dB, dC):
            return self.mamba.mamba(seq)
        return self.mamba(seq, elev_dB=dB, elev_dC=dC, elev_dDelta=dDelta)

    @staticmethod
    def _modifiers_are_zero(
        dDelta: Optional[torch.Tensor],
        dB: Optional[torch.Tensor],
        dC: Optional[torch.Tensor],
    ) -> bool:
        for t in (dDelta, dB, dC):
            if t is not None and t.abs().max().item() > 0:
                return False
        return True

    def forward_4dir(self, seq: torch.Tensor, ndsm: Optional[torch.Tensor]) -> torch.Tensor:
        if ndsm is None:
            return self.mamba.mamba(seq)
        b, l, c = seq.shape
        h = w = int(math.sqrt(l))
        dDelta, dB, dC, dir_alpha, _ = self._elev_modifiers(ndsm, h, w)
        # Keep 4-dir path when GeoDirRouter is active (even if gamma≈0 at warm-start).
        # If no router and all residuals are zero, 4 equal scans == single scan.
        if self.geo_dir_router is None and self._modifiers_are_zero(dDelta, dB, dC):
            return self.mamba.mamba(seq)
        outs = []
        for mode in self.SCAN_MODES_4:
            s_flip, tag = _scan_flips(seq, h, w, mode)
            db_flip = _scan_flips(dB, h, w, mode)[0] if dB is not None else None
            dc_flip = _scan_flips(dC, h, w, mode)[0] if dC is not None else None
            dd_flip = _scan_flips(dDelta, h, w, mode)[0] if dDelta is not None else None
            y = self.mamba(s_flip, elev_dB=db_flip, elev_dC=dc_flip, elev_dDelta=dd_flip)
            outs.append(_scan_unflip(y, h, w, tag))
        stacked = torch.stack(outs, dim=0)  # [4,B,L,C]
        if dir_alpha is not None:
            # dir_alpha [B,4,H,W] -> [4,B,L,1]
            alpha = dir_alpha.flatten(2).permute(1, 0, 2).unsqueeze(-1)
            fused = (stacked * alpha).sum(dim=0)
        else:
            fused = stacked.mean(dim=0)
        return self.dir_fuse(fused)

    def forward(self, seq: torch.Tensor, ndsm: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.scan_mode == 'ss2d_4dir':
            return self.forward_4dir(seq, ndsm)
        return self.forward_single(seq, ndsm)


class EGSSMambaLayer(nn.Module):
    """PPM + EGSS selective scan block (drop-in for MambaLayer when use_egss=True)."""

    def __init__(
        self,
        in_chs: int = 512,
        dim: int = 128,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        last_feat_size: int = 16,
        elev_ch: int = 32,
        use_height_gate: bool = True,
        scan_mode: str = 'single',
        mod_b: bool = True,
        mod_c: bool = True,
        cue_mode: str = 'all',
        egss_decouple: bool = False,
        egss_mod_delta: bool = True,
        egss_geo_dir_fuse: bool = False,
        hgb_k=None,
        hgb_pool_size: int = 32,
        hgb_init_scale: float = 1e-3,
    ):
        super().__init__()
        from geoseg.models.PyramidMamba import ConvBNReLU, HyperGraphResidual

        pool_scales = self._arith_seq(1, last_feat_size, max(1, last_feat_size // 4))
        self.pool_len = len(pool_scales)
        self.hgb = None
        self.pool_layers = nn.ModuleList()
        self.pool_layers.append(nn.Sequential(
            ConvBNReLU(in_chs, dim, kernel_size=1),
            nn.AdaptiveAvgPool2d(1),
        ))
        for pool_scale in pool_scales[1:]:
            self.pool_layers.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(pool_scale),
                ConvBNReLU(in_chs, dim, kernel_size=1),
            ))
        d_model = dim * self.pool_len + in_chs
        self.egss = EGSSCore(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            elev_ch=elev_ch,
            use_height_gate=use_height_gate,
            scan_mode=scan_mode,
            mod_b=mod_b,
            mod_c=mod_c,
            cue_mode=cue_mode,
            egss_decouple=egss_decouple,
            egss_mod_delta=egss_mod_delta,
            egss_geo_dir_fuse=egss_geo_dir_fuse,
        )
        self.d_model = d_model
        if hgb_k is not None:
            self.hgb = HyperGraphResidual(dim=d_model, k=hgb_k, pool_size=hgb_pool_size, init_scale=hgb_init_scale)

    @staticmethod
    def _arith_seq(start, stop, step):
        return list(range(start, stop, step)) if step > 0 else [start]

    def forward(self, x: torch.Tensor, ndsm: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, _, h, w = x.shape
        ppm_out = [x]
        for p in self.pool_layers:
            pool_out = p(x)
            pool_out = F.interpolate(pool_out, (h, w), mode='bilinear', align_corners=False)
            ppm_out.append(pool_out)
        x = torch.cat(ppm_out, dim=1)
        hgb_res = self.hgb(x) if self.hgb is not None else 0
        chs = x.shape[1]
        seq = rearrange(x, 'b c h w -> b (h w) c', b=b, c=chs, h=h, w=w)
        seq = self.egss(seq, ndsm=ndsm)
        x = seq.transpose(1, 2).reshape(b, chs, h, w)
        return x + hgb_res


class EGSSBlock(nn.Module):
    """EGSS MambaLayer + ConvFFN (drop-in for Block when use_egss=True)."""

    def __init__(
        self,
        in_chs: int = 512,
        dim: int = 128,
        hidden_ch: int = 512,
        out_ch: int = 128,
        drop: float = 0.1,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        last_feat_size: int = 16,
        elev_ch: int = 32,
        use_height_gate: bool = True,
        scan_mode: str = 'single',
        mod_b: bool = True,
        mod_c: bool = True,
        cue_mode: str = 'all',
        egss_decouple: bool = False,
        egss_mod_delta: bool = True,
        egss_geo_dir_fuse: bool = False,
        hgb_k=None,
        hgb_pool_size: int = 32,
        hgb_init_scale: float = 1e-3,
    ):
        super().__init__()
        from geoseg.models.PyramidMamba import ConvFFN

        self.mamba = EGSSMambaLayer(
            in_chs=in_chs,
            dim=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            last_feat_size=last_feat_size,
            elev_ch=elev_ch,
            use_height_gate=use_height_gate,
            scan_mode=scan_mode,
            mod_b=mod_b,
            mod_c=mod_c,
            cue_mode=cue_mode,
            egss_decouple=egss_decouple,
            egss_mod_delta=egss_mod_delta,
            egss_geo_dir_fuse=egss_geo_dir_fuse,
            hgb_k=hgb_k,
            hgb_pool_size=hgb_pool_size,
            hgb_init_scale=hgb_init_scale,
        )
        pool_len = self.mamba.pool_len
        self.conv_ffn = ConvFFN(in_ch=dim * pool_len + in_chs, hidden_ch=hidden_ch, out_ch=out_ch, drop=drop)

    def forward(self, x: torch.Tensor, ndsm: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.mamba(x, ndsm=ndsm)
        return self.conv_ffn(x)
