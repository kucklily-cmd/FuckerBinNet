"""ESDF V1: Environment-Semantic Disentangled Frequency representation.

Swin features stay at 1/32 for DSPP/Mamba cost (same as the small-paper block).
X1 is aligned down and fused into X3 before DSPP. Mamba lives only inside the
semantic branch — DSPP is context, not a second Mamba stage.

Ablation switches (all default on for V1):
  use_fdu / use_dar / use_env / use_sgb
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=k // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )


def _arithmetic_sequence(start: int, stop: int, step: int):
    return list(range(start, stop, step))


class DSPP(nn.Module):
    """Same pyramid pooling as MambaLayer, without the SSM.

    Output channels: in_chs + dim * pool_len
    """

    def __init__(self, in_chs: int = 512, dim: int = 128, last_feat_size: int = 16):
        super().__init__()
        pool_scales = _arithmetic_sequence(1, last_feat_size, max(last_feat_size // 4, 1))
        self.pool_len = len(pool_scales)
        self.out_ch = dim * self.pool_len + in_chs
        self.pool_layers = nn.ModuleList()
        self.pool_layers.append(
            nn.Sequential(ConvBNReLU(in_chs, dim, 1), nn.AdaptiveAvgPool2d(1))
        )
        for pool_scale in pool_scales[1:]:
            self.pool_layers.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(pool_scale),
                    ConvBNReLU(in_chs, dim, 1),
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        outs = [x]
        for pool in self.pool_layers:
            y = pool(x)
            y = F.interpolate(y, (h, w), mode="bilinear", align_corners=False)
            outs.append(y)
        return torch.cat(outs, dim=1)


class DeepSemanticFusion(nn.Module):
    """Align skip (X1 at 1/8, or X0) onto X3 and fuse. Output stays at X3 HxW."""

    def __init__(self, ch_deep: int, ch_skip: int, out_ch: int):
        super().__init__()
        self.deep_proj = ConvBNReLU(ch_deep, out_ch, 1)
        self.skip_proj = ConvBNReLU(ch_skip, out_ch, 1)
        self.fuse = ConvBNReLU(out_ch * 2, out_ch, 1)

    def forward(self, deep: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        skip = F.interpolate(
            self.skip_proj(skip), size=deep.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.fuse(torch.cat([self.deep_proj(deep), skip], dim=1))


class FrequencyDecompositionUnit(nn.Module):
    """Learnable three-band FFT split. Frequency is a tool, not the claim."""

    def __init__(self, init_r1: float = 0.22, init_r2: float = 0.48, tau: float = 0.06):
        super().__init__()
        # r1 = 0.08 + 0.40 * σ(raw_r1); gap = 0.08 + 0.40 * σ(raw_gap)
        s1 = min(max((init_r1 - 0.08) / 0.40, 1e-4), 1 - 1e-4)
        s_gap = min(max((init_r2 - init_r1 - 0.08) / 0.40, 1e-4), 1 - 1e-4)
        self.raw_r1 = nn.Parameter(torch.logit(torch.tensor(s1)))
        self.raw_gap = nn.Parameter(torch.logit(torch.tensor(s_gap)))
        self.log_tau = nn.Parameter(torch.log(torch.tensor(float(tau))))

    def boundaries(self) -> Tuple[torch.Tensor, torch.Tensor]:
        r1 = 0.08 + 0.40 * torch.sigmoid(self.raw_r1)
        gap = 0.08 + 0.40 * torch.sigmoid(self.raw_gap)
        r2 = torch.clamp(r1 + gap, max=0.88)
        return r1, r2

    def _radius(self, h: int, w: int, device, dtype) -> torch.Tensor:
        fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32)
        fx = torch.fft.fftfreq(w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        r = torch.sqrt(xx * xx + yy * yy)
        return r / (r.amax() + 1e-8)

    def _masks(self, h: int, w: int, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r1, r2 = self.boundaries()
        tau = self.log_tau.exp().clamp(min=0.02, max=0.2)
        r = self._radius(h, w, device, torch.float32)
        m_l = torch.sigmoid((r1 - r) / tau)
        m_h = torch.sigmoid((r - r2) / tau)
        m_m = torch.sigmoid((r - r1) / tau) * torch.sigmoid((r2 - r) / tau)
        s = m_l + m_m + m_h + 1e-6
        m_l, m_m, m_h = m_l / s, m_m / s, m_h / s
        return m_l[None, None], m_m[None, None], m_h[None, None]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = x.dtype
        h, w = x.shape[-2:]
        m_l, m_m, m_h = self._masks(h, w, x.device)
        x32 = x.float()
        spec = torch.fft.fft2(x32, norm="ortho")
        bands = []
        for mask in (m_l, m_m, m_h):
            rec = torch.fft.ifft2(spec * mask.to(spec.dtype), norm="ortho").real
            bands.append(rec.to(dtype))
        return bands[0], bands[1], bands[2]


class DualAdaptiveRouter(nn.Module):
    """Per-location softmax over {L,M,H} for semantic vs environment paths."""

    def __init__(self, ch: int):
        super().__init__()
        hid = max(ch // 4, 32)
        self.semantic = nn.Sequential(
            nn.Conv2d(ch, hid, 3, padding=1, bias=False),
            nn.BatchNorm2d(hid),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hid, 3, 1),
        )
        self.environment = nn.Sequential(
            nn.Conv2d(ch, hid, 3, padding=1, bias=False),
            nn.BatchNorm2d(hid),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hid, 3, 1),
        )

    def forward(self, ctx, f_l, f_m, f_h):
        alpha = torch.softmax(self.semantic(ctx), dim=1)
        beta = torch.softmax(self.environment(ctx), dim=1)
        bands = torch.stack([f_l, f_m, f_h], dim=1)
        f_s0 = (alpha.unsqueeze(2) * bands).sum(dim=1)
        f_e0 = (beta.unsqueeze(2) * bands).sum(dim=1)
        return f_s0, f_e0, alpha, beta


class SemanticBranch(nn.Module):
    """Global Mamba + local large-kernel DWConv. Mamba is only used here."""

    def __init__(self, ch: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, lk: int = 7):
        super().__init__()
        self.pre = nn.Conv2d(ch, ch, 1, bias=False)
        from mamba_ssm import Mamba
        self.mamba = Mamba(d_model=ch, d_state=d_state, d_conv=d_conv, expand=expand)
        self.ln = nn.LayerNorm(ch)
        self.post = nn.Conv2d(ch, ch, 1, bias=False)
        self.lk = nn.Sequential(
            nn.Conv2d(ch, ch, lk, padding=lk // 2, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        b, c, h, w = x.shape
        tok = x.flatten(2).transpose(1, 2).contiguous()
        tok = self.mamba(tok)
        x = tok.transpose(1, 2).view(b, c, h, w)
        x = self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.post(x)
        return x + self.lk(x)


class EnvironmentBranch(nn.Module):
    """Local illumination / texture variation. Does not classify."""

    def __init__(self, ch: int):
        super().__init__()
        self.dw3 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU6(inplace=True),
        )
        self.dw5 = nn.Sequential(
            nn.Conv2d(ch, ch, 5, padding=2, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU6(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU6(inplace=True),
        )
        self.env_head = nn.Conv2d(ch, 1, 1)
        self.recon_head = nn.Conv2d(ch, 1, 1)

    def forward(self, x: torch.Tensor):
        f_e = self.fuse(torch.cat([self.dw3(x), self.dw5(x)], dim=1))
        g_e = torch.sigmoid(self.env_head(f_e))
        env_pred = torch.sigmoid(self.recon_head(f_e))
        return f_e, g_e, env_pred


class ESDF(nn.Module):
    def __init__(
        self,
        ch: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        use_fdu: bool = True,
        use_dar: bool = True,
        use_env: bool = True,
        use_sgb: bool = True,
    ):
        super().__init__()
        self.use_fdu = use_fdu
        self.use_dar = use_dar
        self.use_env = use_env
        self.use_sgb = use_sgb
        self.fdu = FrequencyDecompositionUnit() if use_fdu else None
        self.dar = DualAdaptiveRouter(ch) if use_dar else None
        self.semantic = SemanticBranch(ch, d_state=d_state, d_conv=d_conv, expand=expand)
        self.environment = EnvironmentBranch(ch) if use_env else None
        self.gamma = nn.Parameter(torch.zeros(1))
        hid = max(ch // 4, 32)
        self.proj = nn.Sequential(
            nn.Conv2d(ch, hid, 1, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, f_context: torch.Tensor):
        if self.fdu is not None:
            f_l, f_m, f_h = self.fdu(f_context)
        else:
            f_l = f_m = f_h = f_context

        if self.dar is not None:
            f_s0, f_e0, alpha, beta = self.dar(f_context, f_l, f_m, f_h)
        else:
            f_s0 = (f_l + f_m + f_h) / 3.0
            f_e0 = f_s0
            alpha = beta = None

        f_s = self.semantic(f_s0)
        if self.environment is not None:
            f_e, g_e, env_pred = self.environment(f_e0)
        else:
            f_e = f_s0.new_zeros(f_s0.shape)
            g_e = f_s0.new_zeros(f_s0[:, :1].shape)
            env_pred = g_e

        if self.use_sgb and self.environment is not None:
            f_clean = f_s - self.gamma * (f_s * g_e)
        else:
            f_clean = f_s

        aux: Dict[str, Optional[torch.Tensor]] = {
            "F_s": f_s,
            "F_e": f_e,
            "G_e": g_e,
            "env_pred": env_pred,
            "alpha": alpha,
            "beta": beta,
            "proj_s": self.proj(f_s),
        }
        return f_clean, aux


class LearnableSoftBandDecomposition(nn.Module):
    """Exact-reconstruction soft L/M/H decomposition using an rFFT.

    The ordered boundaries use a natural sigmoid parameterisation instead of
    hand-clamped radii. Softmax masks form a partition of unity, therefore
    X_L + X_M + X_H reconstructs X up to numerical precision.
    """

    def __init__(self, init_r1: float = 0.22, init_r2: float = 0.48,
                 init_tau: float = 0.08):
        super().__init__()
        if not 0.0 < init_r1 < init_r2 < 1.0:
            raise ValueError("expected 0 < init_r1 < init_r2 < 1")
        self.theta1 = nn.Parameter(torch.logit(torch.tensor(float(init_r1))))
        relative_r2 = (init_r2 - init_r1) / (1.0 - init_r1)
        self.theta2 = nn.Parameter(torch.logit(torch.tensor(float(relative_r2))))
        self.raw_tau = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(init_tau)))))

    def boundaries(self) -> Tuple[torch.Tensor, torch.Tensor]:
        r1 = torch.sigmoid(self.theta1)
        r2 = r1 + (1.0 - r1) * torch.sigmoid(self.theta2)
        return r1, r2

    def temperature(self) -> torch.Tensor:
        return F.softplus(self.raw_tau).clamp(0.02, 0.25)

    @staticmethod
    def _radius(h: int, w: int, device) -> torch.Tensor:
        fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32)
        fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        radius = torch.sqrt(xx.square() + yy.square())
        return radius / radius.amax().clamp_min(1e-6)

    def masks(self, h: int, w: int, device) -> torch.Tensor:
        r = self._radius(h, w, device)
        r1, r2 = self.boundaries()
        tau = self.temperature()
        mid = 0.5 * (r1 + r2)
        low_width = r1.clamp_min(0.05)
        mid_width = (0.5 * (r2 - r1)).clamp_min(0.05)
        high_width = (1.0 - r2).clamp_min(0.05)
        scores = torch.stack([
            -(r / low_width).square(),
            -((r - mid) / mid_width).square(),
            -((1.0 - r) / high_width).square(),
        ], dim=0)
        return torch.softmax(scores / tau, dim=0)[:, None]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = x.dtype
        h, w = x.shape[-2:]
        spec = torch.fft.rfft2(x.float(), norm="ortho")
        masks = self.masks(h, w, x.device)
        bands = [
            torch.fft.irfft2(spec * mask, s=(h, w), norm="ortho").to(dtype)
            for mask in masks
        ]
        return bands[0], bands[1], bands[2]


class SharedDualBandRouter(nn.Module):
    """Shared evidence encoder followed by independent semantic/environment heads.

    Both heads start at uniform routing. The same frequency may serve both
    tasks; beta is deliberately not constrained to be 1-alpha.
    """

    def __init__(self, ch: int, hidden: Optional[int] = None):
        super().__init__()
        hidden = hidden or max(ch // 4, 32)
        proj_ch = max(ch // 4, 16)
        self.band_proj = nn.ModuleList([nn.Conv2d(ch, proj_ch, 1) for _ in range(3)])
        self.context_proj = nn.Conv2d(ch, proj_ch, 1)
        self.encoder = nn.Sequential(
            nn.Conv2d(proj_ch * 4, hidden, 1, bias=False),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
        )
        self.semantic_head = nn.Conv2d(hidden, 3, 1)
        self.environment_head = nn.Conv2d(hidden, 3, 1)
        self.reset_routing()

    def reset_routing(self):
        nn.init.zeros_(self.semantic_head.weight)
        nn.init.zeros_(self.semantic_head.bias)
        nn.init.zeros_(self.environment_head.weight)
        nn.init.zeros_(self.environment_head.bias)

    def forward(self, context: torch.Tensor, bands):
        encoded = self.encoder(torch.cat([
            self.band_proj[i](band) for i, band in enumerate(bands)
        ] + [self.context_proj(context)], dim=1))
        alpha = torch.softmax(self.semantic_head(encoded), dim=1)
        beta = torch.softmax(self.environment_head(encoded), dim=1)
        stack = torch.stack(bands, dim=1)
        f_s0 = (alpha[:, :, None] * stack).sum(dim=1)
        f_e0 = (beta[:, :, None] * stack).sum(dim=1)
        return f_s0, f_e0, alpha, beta


class LocalSemanticAdapter(nn.Module):
    """Small local adapter; global context remains the pretrained b3 Mamba."""

    def __init__(self, ch: int, expand: int = 2, kernel_size: int = 7):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f"semantic kernel must be positive and odd, got {kernel_size}")
        self.norm = nn.GroupNorm(1, ch)
        self.dw = nn.Conv2d(
            ch, ch, kernel_size, padding=kernel_size // 2, groups=ch, bias=False
        )
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, ch * expand, 1),
            nn.GELU(),
            nn.Conv2d(ch * expand, ch, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.dw(self.norm(x)))


class EnvironmentReliabilityBranch(nn.Module):
    """Estimate environment representation and reliability; never classifies."""

    def __init__(self, ch: int):
        super().__init__()
        self.norm = nn.GroupNorm(1, ch)
        self.dw3 = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.dw5 = nn.Conv2d(ch, ch, 5, padding=2, groups=ch, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
        )
        self.gate_head = nn.Conv2d(ch, 1, 1)
        self.illum_head = nn.Conv2d(ch, 1, 1)
        nn.init.constant_(self.gate_head.bias, -2.0)

    def forward(self, x: torch.Tensor):
        x = self.norm(x)
        f_e = self.fuse(torch.cat([self.dw3(x), self.dw5(x)], dim=1))
        gate = torch.sigmoid(self.gate_head(f_e))
        illum = torch.sigmoid(self.illum_head(f_e))
        return f_e, gate, illum


class ESDFR(nn.Module):
    """ESDF-V2: a baseline-preserving residual adapter before the mid-BGS.

    Environment estimation only gates the *new semantic residual*; it never
    subtracts from the pretrained baseline feature. The zero-initialised
    injection gives exact identity at warm start:

        delta = Z(F_s) * (1 - eta * G_e)
        F_out = F + inject(delta),  inject(0) at initialisation
    """

    def __init__(self, ch: int, use_fdu: bool = True, use_dar: bool = True,
                 use_env: bool = True, use_sgb: bool = True,
                 semantic_kernel: int = 7, semantic_mode: str = "local"):
        super().__init__()
        if semantic_mode not in {"local", "identity"}:
            raise ValueError(f"semantic_mode must be local|identity, got {semantic_mode!r}")
        self.use_env_gate = bool(use_sgb and use_env)
        self.fdu = LearnableSoftBandDecomposition() if use_fdu else None
        self.router = SharedDualBandRouter(ch) if (use_fdu and use_dar) else None
        # Alias retained for old diagnostics/configs.
        self.dar = self.router
        self.semantic = (
            LocalSemanticAdapter(ch, kernel_size=semantic_kernel)
            if semantic_mode == "local" else nn.Identity()
        )
        self.environment = EnvironmentReliabilityBranch(ch) if use_env else None
        self.gate_strength_raw = nn.Parameter(torch.tensor(-2.0))
        self.inject = nn.Conv2d(ch, ch, 1)
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)
        if self.router is not None:
            self.router.reset_routing()

    @property
    def gamma(self) -> torch.Tensor:
        # Compatibility key for logging. It is now bounded and gates only delta.
        return torch.sigmoid(self.gate_strength_raw)

    def disentangle(self, f: torch.Tensor):
        if self.fdu is not None:
            bands = self.fdu(f)
            if self.router is not None:
                f_s0, f_e0, alpha, beta = self.router(f, bands)
            else:
                # Safe no-router ablation: exact equal mixture, not a hand-coded
                # "semantic=mid+high/environment=low" assumption.
                f_s0 = f_e0 = sum(bands) / 3.0
                alpha = beta = None
        else:
            bands = (f, f, f)
            f_s0 = f_e0 = f
            alpha = beta = None

        f_s = self.semantic(f_s0)
        if self.environment is not None:
            f_e, g_e, illum = self.environment(f_e0)
        else:
            f_e = g_e = illum = None
        return {
            "F_s": f_s, "F_e": f_e, "G_e": g_e, "illum": illum,
            "alpha": alpha, "beta": beta, "bands": bands,
            "F_s0": f_s0, "F_e0": f_e0,
        }

    def forward(self, f: torch.Tensor):
        aux = self.disentangle(f)
        # Keep the pre-adapter tensor for auxiliary-loss recomputation. The
        # loss path detaches it so auxiliary constraints cannot move the
        # pretrained backbone/b3; segmentation gradients remain unchanged.
        aux["input"] = f
        delta = aux["F_s"]
        if self.use_env_gate and aux["G_e"] is not None:
            delta = delta * (1.0 - self.gamma * aux["G_e"])
        aux["delta"] = delta
        return f + self.inject(delta), aux


class CenteredBandRouter(nn.Module):
    """Identity-centred frequency routing.

    A zero routing head yields alpha=(1/3,1/3,1/3), hence the semantic
    correction is exactly zero rather than an attenuated F/3 feature.
    """

    def __init__(self, ch: int, dual: bool = False):
        super().__init__()
        hidden = max(ch // 4, 32)
        proj_ch = max(ch // 4, 16)
        self.band_proj = nn.ModuleList([nn.Conv2d(ch, proj_ch, 1) for _ in range(3)])
        self.context_proj = nn.Conv2d(ch, proj_ch, 1)
        self.encoder = nn.Sequential(
            nn.Conv2d(proj_ch * 4, hidden, 1, bias=False),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
        )
        self.semantic_head = nn.Conv2d(hidden, 3, 1)
        self.environment_head = nn.Conv2d(hidden, 3, 1) if dual else None
        self.reset_routing()

    def reset_routing(self):
        nn.init.zeros_(self.semantic_head.weight)
        nn.init.zeros_(self.semantic_head.bias)
        if self.environment_head is not None:
            nn.init.zeros_(self.environment_head.weight)
            nn.init.zeros_(self.environment_head.bias)

    def forward(self, context: torch.Tensor, bands):
        evidence = self.encoder(torch.cat([
            self.band_proj[i](band) for i, band in enumerate(bands)
        ] + [self.context_proj(context)], dim=1))
        alpha = torch.softmax(self.semantic_head(evidence), dim=1)
        stack = torch.stack(bands, dim=1)
        # Centering is the key baseline-preserving parameterisation.
        semantic_delta = ((alpha - (1.0 / 3.0))[:, :, None] * stack).sum(dim=1)
        if self.environment_head is None:
            return semantic_delta, None, alpha, None
        beta = torch.softmax(self.environment_head(evidence), dim=1)
        # Compensate the partition-of-unity bands: uniform beta reconstructs F.
        environment = 3.0 * (beta[:, :, None] * stack).sum(dim=1)
        return semantic_delta, environment, alpha, beta


class ESDFV3(nn.Module):
    """Frequency-routed semantic correction with optional environment control.

    Stage ``semantic`` jointly validates FDU and centred semantic routing.
    Stage ``dual`` adds an independent environment route and reliability gate.
    There is no generic local adapter: every non-identity correction must come
    from learned frequency selection.
    """

    def __init__(self, ch: int, stage: str = "semantic", max_residual_scale: float = 0.2):
        super().__init__()
        if stage not in {"semantic", "dual"}:
            raise ValueError(f"ESDFV3 stage must be semantic|dual, got {stage!r}")
        self.stage = stage
        self.max_residual_scale = float(max_residual_scale)
        self.fdu = LearnableSoftBandDecomposition()
        self.router = CenteredBandRouter(ch, dual=stage == "dual")
        self.dar = self.router
        self.semantic_proj = nn.Conv2d(ch, ch, 1, bias=False)
        nn.init.dirac_(self.semantic_proj.weight)
        # 0.2 * sigmoid(logit(0.25)) = 0.05 initial correction scale.
        self.residual_scale_raw = nn.Parameter(torch.logit(torch.tensor(0.25)))
        self.environment = EnvironmentReliabilityBranch(ch) if stage == "dual" else None
        self.gate_strength_raw = nn.Parameter(torch.tensor(-2.0)) if stage == "dual" else None
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        self.router.reset_routing()
        nn.init.dirac_(self.semantic_proj.weight)
        with torch.no_grad():
            self.residual_scale_raw.copy_(torch.logit(self.residual_scale_raw.new_tensor(0.25)))
            if self.gate_strength_raw is not None:
                self.gate_strength_raw.fill_(-2.0)
        if self.environment is not None:
            nn.init.zeros_(self.environment.gate_head.weight)
            nn.init.constant_(self.environment.gate_head.bias, -2.0)

    @property
    def residual_scale(self):
        return self.max_residual_scale * torch.sigmoid(self.residual_scale_raw)

    @property
    def gamma(self):
        if self.gate_strength_raw is None:
            return self.residual_scale.new_zeros(())
        return torch.sigmoid(self.gate_strength_raw)

    def disentangle(self, f: torch.Tensor):
        bands = self.fdu(f)
        semantic_delta, f_e0, alpha, beta = self.router(f, bands)
        delta = self.semantic_proj(semantic_delta)
        if self.environment is None:
            f_e = g_e = illum = None
        else:
            f_e, g_e, illum = self.environment(f_e0)
            delta = delta * (1.0 - self.gamma * g_e)
        return {
            "F_s": f + self.residual_scale * delta,
            "F_e": f_e,
            "G_e": g_e,
            "illum": illum,
            "alpha": alpha,
            "beta": beta,
            "bands": bands,
            "F_s0": f + semantic_delta,
            "F_e0": f_e0,
            "delta": delta,
        }

    def forward(self, f: torch.Tensor):
        aux = self.disentangle(f)
        aux["input"] = f
        return f + self.residual_scale * aux["delta"], aux


class ESDFV4A(nn.Module):
    """Photometric-invariant semantic encoder with a baseline-preserving output.

    Channel normalization removes per-channel brightness and contrast. A small
    local encoder then produces the semantic representation S. The segmentation
    path only receives a zero-initialised residual, so the warm-started mid-BGS
    output is unchanged before training.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 1, bias=False),
        )
        self.proj = nn.Conv2d(ch, ch, 1, bias=False)
        self.inject = nn.Conv2d(ch, ch, 1)
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        nn.init.dirac_(self.proj.weight)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)

    @staticmethod
    def _channel_norm(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        return (x - mean) / std

    def encode(self, f: torch.Tensor) -> torch.Tensor:
        return self.local(self._channel_norm(f))

    def forward(self, f: torch.Tensor):
        semantic = self.encode(f)
        delta = self.proj(semantic) - f
        return f + self.inject(delta), {
            "S": semantic,
            "input": f,
            "delta": delta,
            "F_s": semantic,
            "F_e": None,
            "G_e": None,
            "illum": None,
            "alpha": None,
            "beta": None,
        }


class EnvironmentCueEncoder(nn.Module):
    """Compact environment descriptor from illumination and local variation."""

    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, ch, 1, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 1, bias=False),
        )

    @staticmethod
    def cues(x: torch.Tensor) -> torch.Tensor:
        channel_mean = x.mean(dim=1, keepdim=True)
        channel_std = x.std(dim=1, keepdim=True)
        local = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
        local_mean = local.mean(dim=1, keepdim=True)
        local_var = (x - local).square().mean(dim=1, keepdim=True)
        illumination = F.avg_pool2d(x, kernel_size=9, stride=1, padding=4).mean(dim=1, keepdim=True)
        high_frequency = (x - local).abs().mean(dim=1, keepdim=True)
        return torch.cat([
            channel_mean, channel_std, local_mean, local_var, illumination, high_frequency,
        ], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.cues(x))


class ESDFV4B(nn.Module):
    """Semantic/environment disentanglement with reconstruction and swapping.

    Only the semantic representation enters the segmentation residual. The
    environment representation is trained by reconstruction and cross-view
    swapping, so an incorrect environment estimate cannot erase baseline features.
    """

    def __init__(self, ch: int):
        super().__init__()
        self.semantic = ESDFV4A(ch)
        self.environment = EnvironmentCueEncoder(ch)
        self.reconstructor = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 1, bias=False),
        )

    def reset_conservative_bias(self):
        self.semantic.reset_conservative_bias()

    def encode_semantic(self, feature: torch.Tensor) -> torch.Tensor:
        return self.semantic.encode(feature)

    def encode_environment(self, feature: torch.Tensor) -> torch.Tensor:
        return self.environment(feature)

    def reconstruct(self, semantic: torch.Tensor, environment: torch.Tensor) -> torch.Tensor:
        return self.reconstructor(torch.cat([semantic, environment], dim=1))

    def forward(self, feature: torch.Tensor):
        output, aux = self.semantic(feature)
        aux["F_e"] = self.encode_environment(feature)
        return output, aux


class ESDFV4R(ESDFV4B):
    """Route a canonical-environment reconstruction into the segmentation residual.

    The image-specific environment still explains photometric change, but it is
    not the environment used for segmentation. A learned canonical environment
    asks what the same semantic content looks like after illumination is replaced.
    """

    def __init__(self, ch: int):
        super().__init__(ch)
        self.canonical_environment = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def reset_conservative_bias(self):
        super().reset_conservative_bias()
        if hasattr(self, "canonical_environment"):
            self.canonical_environment.data.zero_()

    def forward(self, feature: torch.Tensor):
        semantic = self.encode_semantic(feature)
        environment = self.encode_environment(feature)
        canonical = self.canonical_environment.expand(
            feature.shape[0], -1, feature.shape[-2], feature.shape[-1]
        )
        delta = self.reconstruct(semantic, canonical) - feature
        aux = {
            "S": semantic,
            "input": feature,
            "delta": delta,
            "F_s": semantic,
            "F_e": environment,
            "G_e": None,
            "illum": None,
            "alpha": None,
            "beta": None,
        }
        return feature + self.semantic.inject(delta), aux


class SpatialEnvironment(nn.Module):
    """Coarse spatial environment residual. An 8x8 grid cannot copy object shape."""

    def __init__(self, ch: int, grid: int = 8):
        super().__init__()
        self.grid = grid
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 1, bias=False),
        )
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, environment: torch.Tensor) -> torch.Tensor:
        coarse = F.adaptive_avg_pool2d(environment, self.grid)
        delta = self.net(coarse)
        return F.interpolate(
            delta, size=environment.shape[-2:], mode="bilinear", align_corners=False
        )


class ESDFV4S(ESDFV4R):
    """Add a low-frequency spatial environment on top of the canonical vector.

    The image-specific environment is pooled to a coarse grid before it can
    enter segmentation. At initialization the spatial residual is zero, so the
    output matches the warm-started V4-R model.
    """

    def __init__(self, ch: int):
        super().__init__(ch)
        self.spatial_environment = SpatialEnvironment(ch)

    def reset_conservative_bias(self):
        super().reset_conservative_bias()
        if hasattr(self, "spatial_environment"):
            self.spatial_environment.reset_conservative_bias()

    def forward(self, feature: torch.Tensor):
        semantic = self.encode_semantic(feature)
        environment = self.encode_environment(feature)
        canonical = self.canonical_environment.expand(
            feature.shape[0], -1, feature.shape[-2], feature.shape[-1]
        )
        spatial = self.spatial_environment(environment)
        delta = self.reconstruct(semantic, canonical + spatial) - feature
        aux = {
            "S": semantic,
            "input": feature,
            "delta": delta,
            "spatial": spatial,
            "F_s": semantic,
            "F_e": environment,
            "G_e": None,
            "illum": None,
            "alpha": None,
            "beta": None,
        }
        return feature + self.semantic.inject(delta), aux


class BoundaryEnvironmentGate(nn.Module):
    """Scale the shared boundary stream with a coarse environment field.

    The multiplier is 1 at initialization, so both the residual add and the
    graph still see the original boundary.
    """

    def __init__(self, ch: int, grid: int = 8):
        super().__init__()
        self.grid = grid
        self.scale = nn.Conv2d(ch, 1, 1)
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)

    def forward(self, environment: torch.Tensor, boundary: torch.Tensor) -> torch.Tensor:
        coarse = F.adaptive_avg_pool2d(environment, self.grid)
        field = self.scale(coarse)
        field = F.interpolate(
            field, size=boundary.shape[-2:], mode="bilinear", align_corners=False
        )
        return boundary * (1 + torch.tanh(field))


class ESDFV4M(ESDFV4B):
    """Two canonical environments, mixed by the semantic representation.

    A single canonical vector has to serve both roofs and vegetation. The
    mixture can give them different canonical appearances. Both prototypes and
    the router start at zero, so the residual injection is still an identity.
    """

    def __init__(self, ch: int, prototypes: int = 2):
        super().__init__(ch)
        self.prototypes = prototypes
        self.canonical_bank = nn.Parameter(torch.zeros(prototypes, ch, 1, 1))
        self.router = nn.Conv2d(ch, prototypes, 1)
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        super().reset_conservative_bias()
        if hasattr(self, "canonical_bank"):
            self.canonical_bank.data.zero_()
        if hasattr(self, "router"):
            nn.init.zeros_(self.router.weight)
            nn.init.zeros_(self.router.bias)

    def canonical_field(self, semantic: torch.Tensor) -> torch.Tensor:
        mixture = torch.softmax(self.router(semantic), dim=1)
        bank = self.canonical_bank.view(1, self.prototypes, -1, 1, 1)
        return (mixture.unsqueeze(2) * bank).sum(dim=1)

    def forward(self, feature: torch.Tensor):
        semantic = self.encode_semantic(feature)
        environment = self.encode_environment(feature)
        canonical = self.canonical_field(semantic)
        delta = self.reconstruct(semantic, canonical) - feature
        aux = {
            "S": semantic,
            "input": feature,
            "delta": delta,
            "F_s": semantic,
            "F_e": environment,
            "G_e": None,
            "illum": None,
            "alpha": None,
            "beta": None,
        }
        return feature + self.semantic.inject(delta), aux


class ESDFV4G(ESDFV4R):
    """V4-R plus an environment gate on the boundary stream."""

    def __init__(self, ch: int):
        super().__init__(ch)
        self.boundary_gate = BoundaryEnvironmentGate(ch)

    def reset_conservative_bias(self):
        super().reset_conservative_bias()
        if hasattr(self, "boundary_gate"):
            self.boundary_gate.reset_conservative_bias()


class _GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float):
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.scale * grad_output, None


def gradient_reverse(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _GradientReverse.apply(x, scale)


class V5SemanticEncoder(nn.Module):
    """Multi-scale semantic path used by the intervention-supervised ESDF-V5."""

    def __init__(self, ch: int, use_fdu: bool = False):
        super().__init__()
        self.use_fdu = bool(use_fdu)
        self.stem = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
        )
        self.fdu = FrequencyDecompositionUnit() if self.use_fdu else None
        self.band_fuse = (
            nn.Sequential(
                nn.Conv2d(ch * 4, ch, 1, bias=False),
                nn.GroupNorm(1, ch),
                nn.GELU(),
            )
            if self.use_fdu else None
        )
        self.local = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.context = nn.Conv2d(
            ch, ch, 7, padding=6, dilation=2, groups=ch, bias=False
        )
        self.mix = nn.Sequential(
            nn.GroupNorm(1, ch * 2),
            nn.GELU(),
            nn.Conv2d(ch * 2, ch, 1, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
        )

    def forward(self, feature: torch.Tensor, detail: Optional[torch.Tensor]) -> torch.Tensor:
        if detail is None:
            detail = torch.zeros_like(feature)
        base = self.stem(torch.cat([feature, detail], dim=1))
        if self.fdu is not None:
            low, middle, high = self.fdu(base)
            base = self.band_fuse(torch.cat([base, low, middle, high], dim=1))
        return base + self.mix(torch.cat([self.local(base), self.context(base)], dim=1))


class V5EnvironmentEncoder(nn.Module):
    """Bandwidth-limited environment representation.

    The fixed low-resolution bottleneck makes copying small objects and sharp
    category boundaries into the environment path deliberately difficult.
    """

    def __init__(self, ch: int, env_ch: int = 32, grid: int = 8):
        super().__init__()
        self.grid = int(grid)
        self.local = nn.Sequential(
            nn.Conv2d(ch, env_ch, 1, bias=False),
            nn.GroupNorm(1, env_ch),
            nn.GELU(),
            nn.Conv2d(env_ch, env_ch, 3, padding=1, bias=False),
            nn.GroupNorm(1, env_ch),
            nn.GELU(),
        )
        self.field_head = nn.Conv2d(env_ch, 1, 1)

    def forward(self, feature: torch.Tensor):
        pooled = F.adaptive_avg_pool2d(feature, (self.grid, self.grid))
        local = self.local(pooled)
        global_code = local.mean(dim=(2, 3))
        field = torch.sigmoid(self.field_head(local))
        return global_code, local, field


class ESDFV5(nn.Module):
    """Environment-intervention supervised semantic representation.

    ``semantic`` removes the unconstrained original-feature bypass.
    ``environment`` adds an identifiable, low-bandwidth environment branch but
    does not feed it to segmentation. ``corrected`` enables a bounded FiLM
    correction as a later ablation.
    """

    VALID_STAGES = ("semantic", "environment", "corrected")

    def __init__(self, ch: int, stage: str = "semantic", use_fdu: bool = False,
                 env_ch: int = 32, env_grid: int = 8, correction_limit: float = 0.10):
        super().__init__()
        if stage not in self.VALID_STAGES:
            raise ValueError(f"unknown ESDF-V5 stage: {stage!r}")
        self.stage = stage
        self.semantic = V5SemanticEncoder(ch, use_fdu=use_fdu)
        self.environment = (
            V5EnvironmentEncoder(ch, env_ch=env_ch, grid=env_grid)
            if stage in ("environment", "corrected") else None
        )
        self.env_param_head = (
            nn.Sequential(
                nn.Linear(env_ch, env_ch),
                nn.GELU(),
                nn.Linear(env_ch, 8),
            )
            if self.environment is not None else None
        )
        self.env_type_head = (
            nn.Sequential(nn.Linear(env_ch, env_ch), nn.GELU(), nn.Linear(env_ch, 3))
            if self.environment is not None else None
        )
        self.semantic_env_head = nn.Sequential(
            nn.Linear(ch, max(ch // 2, 32)),
            nn.GELU(),
            nn.Linear(max(ch // 2, 32), 8),
        )
        self.env_class_head = (
            nn.Conv2d(env_ch, 6, 1) if self.environment is not None else None
        )
        self.correction_limit = float(correction_limit)
        self.correction = (
            nn.Linear(env_ch, ch * 2) if stage == "corrected" else None
        )
        self.canonical_environment = (
            nn.Parameter(torch.zeros(1, env_ch)) if stage == "corrected" else None
        )
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        if self.correction is not None:
            nn.init.zeros_(self.correction.weight)
            nn.init.zeros_(self.correction.bias)
        if self.canonical_environment is not None:
            self.canonical_environment.data.zero_()

    def predict_environment_delta(
        self, original_global: torch.Tensor, augmented_global: torch.Tensor
    ):
        if self.env_param_head is None:
            raise RuntimeError("environment prediction requires the environment stage")
        delta = augmented_global - original_global
        return self.env_param_head(delta), self.env_type_head(delta)

    def predict_environment_from_semantic(
        self, original_semantic: torch.Tensor, augmented_semantic: torch.Tensor,
        reverse_scale: float,
    ) -> torch.Tensor:
        delta = (augmented_semantic - original_semantic).mean(dim=(2, 3))
        return self.semantic_env_head(gradient_reverse(delta, reverse_scale))

    def classify_environment(
        self, environment_local: torch.Tensor, reverse_scale: float
    ) -> torch.Tensor:
        if self.env_class_head is None:
            raise RuntimeError("environment class probe requires the environment stage")
        return self.env_class_head(gradient_reverse(environment_local, reverse_scale))

    def forward(self, feature: torch.Tensor, detail: Optional[torch.Tensor] = None):
        semantic = self.semantic(feature, detail)
        environment_global = environment_local = environment_field = None
        correction = semantic.new_zeros(())
        output = semantic
        if self.environment is not None:
            environment_global, environment_local, environment_field = self.environment(feature)
        if self.correction is not None:
            canonical = self.canonical_environment.expand_as(environment_global)
            gamma_beta = self.correction(environment_global - canonical)
            gamma, beta = gamma_beta.chunk(2, dim=1)
            gamma = self.correction_limit * torch.tanh(gamma)[:, :, None, None]
            beta = self.correction_limit * torch.tanh(beta)[:, :, None, None]
            field = F.interpolate(
                environment_field, size=semantic.shape[-2:],
                mode="bilinear", align_corners=False,
            )
            correction = semantic * gamma + beta * (2.0 * field - 1.0)
            output = semantic + correction
        return output, {
            "S": semantic,
            "input": feature,
            "F_s": semantic,
            "F_e": environment_local,
            "env_global": environment_global,
            "env_local": environment_local,
            "env_field": environment_field,
            "correction": correction,
        }


class BCM(nn.Module):
    """Boundary Confidence Modulation before BGS.

    The multiplier is 2 * sigmoid(f(F_R, F_B)). A zero-initialized final layer
    gives multiplier 1, so the warm-started boundary stream is unchanged.
    """

    def __init__(self, ch: int):
        super().__init__()
        hid = max(ch // 4, 32)
        self.net = nn.Sequential(
            nn.Conv2d(ch * 2, hid, 1, bias=False),
            nn.BatchNorm2d(hid),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hid, 1, 1),
        )
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, region: torch.Tensor, boundary: torch.Tensor):
        confidence = torch.sigmoid(self.net(torch.cat([region, boundary], dim=1)))
        return boundary * (2 * confidence), confidence


class ESDFV6LowHigh(nn.Module):
    """Zero-initialized residual ESDF separating low-frequency illumination fields
    from high-frequency canopy/vehicle structure without destroying the main stream.

    Integrates FreqFusion-style (TPAMI 2024) spatially-variant kernel-softmax
    Adaptive Low-Pass / High-Pass decomposition so object interiors are smoothed
    while Car/Building boundaries retain high-frequency sharpness.
    """

    def __init__(self, ch: int = 128, env_ch: int = 32, env_grid: int = 8,
                 low_kernel: int = 15, alpf_k: int = 3, film_limit: float = 0.15):
        super().__init__()
        self.low_kernel = int(low_kernel)
        self.alpf_k = int(alpf_k)
        self.film_limit = float(film_limit)

        # Spatially-variant ALPF/AHPF kernel generator (FreqFusion TPAMI 2024)
        self.alpf_gen = nn.Conv2d(ch, alpf_k * alpf_k, kernel_size=3, padding=1)
        self.ahpf_gen = nn.Conv2d(ch, alpf_k * alpf_k, kernel_size=3, padding=1)

        self.env_encoder = V5EnvironmentEncoder(ch, env_ch=env_ch, grid=env_grid)
        self.env_param_head = nn.Sequential(
            nn.Linear(env_ch, env_ch),
            nn.GELU(),
            nn.Linear(env_ch, 8),
        )
        self.env_type_head = nn.Sequential(
            nn.Linear(env_ch, env_ch),
            nn.GELU(),
            nn.Linear(env_ch, 3),
        )
        self.low_film = nn.Conv2d(env_ch, ch * 2, kernel_size=1)

        # High-frequency / local texture path (1x1 + 3x3 only; no large dilation that blurs Car)
        self.high_enhance = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, kernel_size=1, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
        )

        self.out_proj = nn.Conv2d(ch * 2, ch, kernel_size=1)
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        nn.init.zeros_(self.alpf_gen.weight)
        nn.init.zeros_(self.alpf_gen.bias)
        nn.init.zeros_(self.ahpf_gen.weight)
        nn.init.zeros_(self.ahpf_gen.bias)
        nn.init.zeros_(self.low_film.weight)
        nn.init.zeros_(self.low_film.bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def predict_environment_delta(self, orig_global: torch.Tensor, aug_global: torch.Tensor):
        delta = aug_global - orig_global
        return self.env_param_head(delta), self.env_type_head(delta)

    def _apply_spatial_lpf(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        k = self.alpf_k
        patches = F.unfold(x, kernel_size=k, padding=k // 2).view(b, c, k * k, h, w)
        return (patches * weights.unsqueeze(1)).sum(dim=2)

    def forward(self, feature: torch.Tensor, detail: Optional[torch.Tensor] = None):
        pad = self.low_kernel // 2
        f_macro_low = F.avg_pool2d(feature, kernel_size=self.low_kernel, stride=1, padding=pad)

        # FreqFusion ALPF (kernel-wise softmax guarantees positive sum-to-one low-pass filter)
        w_lp = torch.softmax(self.alpf_gen(feature), dim=1)
        f_alpf = self._apply_spatial_lpf(feature, w_lp)
        f_low = 0.5 * (f_macro_low + f_alpf)

        # FreqFusion AHPF: identity minus kernel-wise softmax low-pass
        w_hp_lp = torch.softmax(self.ahpf_gen(feature), dim=1)
        f_high = (feature - self._apply_spatial_lpf(feature, w_hp_lp)) + (feature - f_macro_low) * 0.5

        env_global, env_local, env_field = self.env_encoder(f_low)
        env_up = F.interpolate(
            env_local, size=feature.shape[-2:], mode="bilinear", align_corners=False
        )
        gamma, beta = self.low_film(env_up).chunk(2, dim=1)
        gamma = self.film_limit * torch.tanh(gamma)
        beta = self.film_limit * torch.tanh(beta)

        f_low_clean = f_low * (1.0 - gamma) - beta
        f_high_refined = f_high + self.high_enhance(f_high)

        delta = self.out_proj(torch.cat([f_low_clean, f_high_refined], dim=1))
        out = feature + delta
        semantic_low = f_low_clean + delta
        return out, {
            "S": semantic_low,
            "S_high": f_high_refined,
            "input": feature,
            "F_s": semantic_low,
            "F_e": env_local,
            "env_global": env_global,
            "env_local": env_local,
            "env_field": env_field,
            "correction": delta,
        }


class SupervisedBCM(nn.Module):
    """GT-boundary supervised Boundary Confidence Modulation."""

    def __init__(self, ch: int = 128):
        super().__init__()
        self.edge_net = nn.Sequential(
            nn.Conv2d(ch * 2, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, ch // 2),
            nn.GELU(),
        )
        self.edge_head = nn.Conv2d(ch // 2, 1, kernel_size=1)
        self.channel_gate = nn.Conv2d(ch // 2, ch, kernel_size=1)
        self.scale = nn.Parameter(torch.zeros(1, ch, 1, 1))
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        nn.init.zeros_(self.channel_gate.weight)
        nn.init.zeros_(self.channel_gate.bias)
        self.scale.data.zero_()

    def forward(self, region: torch.Tensor, boundary: torch.Tensor):
        if region.shape[-2:] != boundary.shape[-2:]:
            region = F.interpolate(
                region, size=boundary.shape[-2:], mode="bilinear", align_corners=False
            )
        feat = self.edge_net(torch.cat([region, boundary], dim=1))
        edge_logits = self.edge_head(feat)
        edge_prob = torch.sigmoid(edge_logits)
        ch_mod = torch.tanh(self.channel_gate(feat))
        gain = 1.0 + torch.tanh(self.scale) * (edge_prob - 0.5 + 0.5 * ch_mod)
        return boundary * gain, edge_logits


class HaarWaveletTransform(nn.Module):
    """Exact parameter-free 2D Haar wavelet transform (stride 2).

    Splits an input tensor (B, C, H, W) into:
        LL: low-frequency structural approximation  (B, C, H/2, W/2)
        HL: horizontal high-frequency edge band     (B, C, H/2, W/2)
        LH: vertical high-frequency edge band       (B, C, H/2, W/2)
        HH: diagonal high-frequency corner band     (B, C, H/2, W/2)
    """

    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        hl = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
        lh = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        kernels = torch.stack([ll, hl, lh, hh], dim=0).unsqueeze(1)
        self.register_buffer("kernels", kernels, persistent=False)

    def forward(self, x: torch.Tensor):
        b, c, h, w = x.shape
        weight = self.kernels.to(dtype=x.dtype, device=x.device).repeat(c, 1, 1, 1)
        out = F.conv2d(x, weight, stride=2, groups=c)
        out = out.view(b, c, 4, h // 2, w // 2)
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]


class _EdgeEnhancer(nn.Module):
    """f_ee(x) = x + Conv1x1(x - AvgPool3x3(x)) from FSDENet Eq.(21)."""

    def __init__(self, ch: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        diff = x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        return x + self.proj(diff)


class HWDEBypass(nn.Module):
    """Haar Wavelet Detail Enhancement (HWDE) bypass branch (FSDENet Eq. 18-25).

    Operates directly on the input image I (B, 3, H, W) and shallow feature x0
    (B, C_0, H/4, W/4), bypassing deep encoder downsampling/smoothing to deliver
    uncorrupted orthogonal high-frequency edges (Car/Building) and multi-scale
    low-frequency contour residuals (Tree/LowVeg boundary) to the 1/4 fusion stage.
    """

    def __init__(self, in_ch: int = 3, x0_ch: int = 128, out_ch: int = 128, mid_ch: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.dwt = HaarWaveletTransform()

        # Eq.(19): low-frequency LL and directional high-frequency (HL + LH + HH)
        self.low_proj = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.high_proj = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        # Eq.(20-23): 3-stage multi-scale contour extraction on LL
        self.fe0_conv = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.fe_gates = nn.ModuleList([
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1) for _ in range(3)
        ])
        self.ee_blocks = nn.ModuleList([
            _EdgeEnhancer(mid_ch) for _ in range(3)
        ])
        self.low_edge_fuse = nn.Sequential(
            nn.Conv2d(mid_ch * 4, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        # Eq.(24): 5x5 depthwise inverted bottleneck on directional high-frequency
        self.high_enhance = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch * 2),
            nn.Conv2d(mid_ch * 2, mid_ch * 2, kernel_size=5, padding=2, groups=mid_ch * 2, bias=False),
            nn.BatchNorm2d(mid_ch * 2),
            nn.GELU(),
            nn.Conv2d(mid_ch * 2, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
        )

        # Eq.(25): Channel attention fusion + stride-2 alignment to 1/4 scale (256x256)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid_ch, max(mid_ch // 4, 16), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(mid_ch // 4, 16), mid_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.to_quarter = nn.Sequential(
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.x0_align = nn.Sequential(
            nn.Conv2d(x0_ch + out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        # Zero-initialized residual projection so epoch-0 behavior is exact baseline/1a
        self.out_proj = nn.Conv2d(out_ch, out_ch, kernel_size=1)
        self.reset_conservative_bias()

    def reset_conservative_bias(self):
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, img: torch.Tensor, x0: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.stem(img)
        ll, hl, lh, hh = self.dwt(x)  # (B, mid_ch, H/2, W/2)
        f_low = self.low_proj(ll)
        f_high = self.high_proj(hl + lh + hh)

        fe0 = self.fe0_conv(ll)
        fe = fe0
        ee_list = [fe0]
        for gate, ee in zip(self.fe_gates, self.ee_blocks):
            fe = torch.sigmoid(gate(F.avg_pool2d(fe, kernel_size=3, stride=1, padding=1)))
            ee_list.append(ee(fe))
        f_low_prime = f_low + self.low_edge_fuse(torch.cat(ee_list, dim=1))
        f_high_prime = self.high_enhance(f_high)

        merged = f_low_prime + f_high_prime
        f_wavelet = merged * self.ca(merged) + f_low + f_high  # (B, mid_ch, H/2, W/2)
        f_quarter = self.to_quarter(f_wavelet)  # (B, out_ch, H/4, W/4)
        if x0 is not None:
            if f_quarter.shape[-2:] != x0.shape[-2:]:
                f_quarter = F.interpolate(
                    f_quarter, size=x0.shape[-2:], mode="bilinear", align_corners=False
                )
            f_quarter = self.x0_align(torch.cat([f_quarter, x0], dim=1))
        return self.out_proj(f_quarter)


