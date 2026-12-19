"""Geo-DSPP: DSM geometry priors for dynamic pyramid pooling and scale routing."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_gn(in_ch: int, out_ch: int, k: int = 3) -> nn.Sequential:
    g = min(8, out_ch)
    while out_ch % g != 0 and g > 1:
        g -= 1
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=k // 2, bias=False),
        nn.GroupNorm(g, out_ch),
        nn.GELU(),
    )


def lowpass(x: torch.Tensor, scale: int = 4) -> torch.Tensor:
    """Bilinear downsample-upsample low-pass (differentiable, parameter-free)."""
    if scale <= 1:
        return x
    h, w = x.shape[-2:]
    yh = max(1, h // scale)
    yw = max(1, w // scale)
    y = F.interpolate(x, size=(yh, yw), mode='bilinear', align_corners=False)
    return F.interpolate(y, size=(h, w), mode='bilinear', align_corners=False)


def rgb_to_gray(rgb: torch.Tensor) -> torch.Tensor:
    """RGB [B,3,H,W] -> gray [B,1,H,W]. Accepts ImageNet-normalized tensors."""
    if rgb.shape[1] == 1:
        return rgb
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    return 0.2989 * r + 0.5870 * g + 0.1140 * b


class LocalWindowCrossAttention(nn.Module):
    """Lightweight local-window cross-attention: Q from DSM, K/V from RGB cues."""

    def __init__(self, dim: int = 32, window: int = 8, num_heads: int = 4):
        super().__init__()
        self.window = window
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0
        self.q_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.k_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.v_proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.out = nn.Conv2d(dim, dim, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, q_feat: torch.Tensor, kv_feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = q_feat.shape
        win = self.window
        pad_h = (win - h % win) % win
        pad_w = (win - w % win) % win
        if pad_h or pad_w:
            q_feat = F.pad(q_feat, (0, pad_w, 0, pad_h))
            kv_feat = F.pad(kv_feat, (0, pad_w, 0, pad_h))
        _, _, hp, wp = q_feat.shape
        nh, nw = hp // win, wp // win

        def _win(t):
            t = t.view(b, c, nh, win, nw, win).permute(0, 2, 4, 1, 3, 5).contiguous()
            return t.view(b * nh * nw, c, win * win)

        q = _win(self.q_proj(q_feat))
        k = _win(self.k_proj(kv_feat))
        v = _win(self.v_proj(kv_feat))
        heads = self.num_heads
        hd = self.head_dim
        q = q.view(-1, heads, hd, win * win).transpose(2, 3)
        k = k.view(-1, heads, hd, win * win).transpose(2, 3)
        v = v.view(-1, heads, hd, win * win).transpose(2, 3)
        attn = torch.softmax((q @ k.transpose(-1, -2)) * (hd ** -0.5), dim=-1)
        out = (attn @ v).transpose(2, 3).contiguous().view(-1, c, win, win)
        out = out.view(b, nh, nw, c, win, win).permute(0, 3, 1, 4, 2, 5).contiguous()
        out = out.view(b, c, hp, wp)
        if pad_h or pad_w:
            out = out[:, :, :h, :w]
        return self.out(out)


class RGBGuidedFreqPurify(nn.Module):
    """Frequency-band cleaning of nDSM with optional RGB-guided local CA."""

    def __init__(self, spec_ch: int = 16, feat_ch: int = 32, lowpass_scale: int = 4, window: int = 8):
        super().__init__()
        self.lowpass_scale = lowpass_scale
        self.spec_proj = nn.Conv2d(2, spec_ch, 1, bias=False)
        self.gate = nn.Sequential(
            nn.Conv2d(4, spec_ch, 1, bias=True),
            nn.Sigmoid(),
        )
        self.to_height = nn.Conv2d(spec_ch, 1, 1, bias=True)
        self.dsm_enc = _conv_gn(spec_ch, feat_ch)
        self.rgb_enc = _conv_gn(2, feat_ch)
        self.ca = LocalWindowCrossAttention(dim=feat_ch, window=window)
        self.ca_to_h = nn.Conv2d(feat_ch, 1, 1, bias=True)
        nn.init.zeros_(self.ca_to_h.weight)
        nn.init.zeros_(self.ca_to_h.bias)
        self.gamma_ca = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        ndsm: torch.Tensor,
        rgb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (H_tilde, H_low, H_high), each [B,1,H,W]."""
        if ndsm.dim() == 3:
            ndsm = ndsm.unsqueeze(1)
        h = ndsm
        h_l = lowpass(h, self.lowpass_scale)
        h_h = h - h_l
        if rgb is not None:
            gray = rgb_to_gray(rgb)
            if gray.shape[-2:] != h.shape[-2:]:
                gray = F.interpolate(gray, size=h.shape[-2:], mode='bilinear', align_corners=False)
            i_l = lowpass(gray, self.lowpass_scale)
            i_h = gray - i_l
        else:
            i_l = torch.zeros_like(h_l)
            i_h = torch.zeros_like(h_h)

        spec = self.spec_proj(torch.cat([h_l, h_h], dim=1))
        gate = self.gate(torch.cat([h_l, h_h, i_l, i_h], dim=1))
        cleaned = spec * gate
        h_tilde = self.to_height(cleaned)

        if rgb is not None:
            q = self.dsm_enc(cleaned)
            kv = self.rgb_enc(torch.cat([i_l, i_h], dim=1))
            ca = self.ca(q, kv)
            h_tilde = h_tilde + self.gamma_ca * self.ca_to_h(ca)

        h_tilde_l = lowpass(h_tilde, self.lowpass_scale)
        h_tilde_h = h_tilde - h_tilde_l
        return h_tilde, h_tilde_l, h_tilde_h


class GeometricPriorBank(nn.Module):
    """Explicit geometric priors from purified height + light PriorEncoder."""

    def __init__(self, out_ch: int = 32):
        super().__init__()
        # elev, low, high_energy, grad, ori_cos, ori_sin, rough, relief -> 8
        self.encoder = nn.Sequential(
            _conv_gn(8, out_ch),
            _conv_gn(out_ch, out_ch),
        )
        self.route_head = nn.Conv2d(out_ch, out_ch, 1, bias=True)
        self.pool_head = nn.Conv2d(out_ch, out_ch, 1, bias=True)

    @staticmethod
    def _build_priors(h: torch.Tensor, h_l: torch.Tensor, h_h: torch.Tensor) -> torch.Tensor:
        kx = h.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
        ky = h.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3)
        gx = F.conv2d(h, kx, padding=1)
        gy = F.conv2d(h, ky, padding=1)
        grad = torch.sqrt(gx * gx + gy * gy + 1e-6)
        ang = torch.atan2(gy, gx + 1e-6)
        ori_c = torch.cos(ang)
        ori_s = torch.sin(ang)
        mu = F.avg_pool2d(h, 5, stride=1, padding=2)
        mu2 = F.avg_pool2d(h * h, 5, stride=1, padding=2)
        rough = torch.sqrt((mu2 - mu * mu).clamp_min(0.0) + 1e-6)
        # local max-min via pooled approx
        h_max = F.max_pool2d(h, 5, stride=1, padding=2)
        h_min = -F.max_pool2d(-h, 5, stride=1, padding=2)
        relief = h_max - h_min
        high_e = torch.abs(h_h)
        return torch.cat([h, h_l, high_e, grad, ori_c, ori_s, rough, relief], dim=1)

    def forward(
        self,
        h_tilde: torch.Tensor,
        h_low: torch.Tensor,
        h_high: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (E_route, E_pool, prior_maps[B,8,H,W])."""
        priors = self._build_priors(h_tilde, h_low, h_high)
        e = self.encoder(priors)
        return self.route_head(e), self.pool_head(e), priors


class HeightAffinityPool(nn.Module):
    """Height-similarity soft pooling on a coarse s×s grid (avg-pool cost)."""

    def __init__(self, kernel: int = 3, sigma: float = 0.15, rho: float = 1.5, use_low: bool = False):
        super().__init__()
        self.kernel = kernel if kernel % 2 == 1 else kernel + 1
        self.sigma = sigma
        self.rho = rho
        self.use_low = use_low
        # learnable log-bandwidth (positive via softplus)
        self.log_sigma = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(sigma)))))
        self.grad_eta = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        x: torch.Tensor,
        height: torch.Tensor,
        height_low: Optional[torch.Tensor] = None,
        grad: Optional[torch.Tensor] = None,
        out_size: int = 1,
    ) -> torch.Tensor:
        """
        x: [B,C,H,W], height: [B,1,H,W]
        Returns pooled feature at out_size×out_size then caller may upsample.
        """
        b, c, h, w = x.shape
        s = max(1, int(out_size))
        feat = F.adaptive_avg_pool2d(x, (s, s)) if (h, w) != (s, s) else x
        # start from adaptive avg as content, refine with affinity on grid
        ht = height_low if (self.use_low and height_low is not None) else height
        ht = F.interpolate(ht, size=(s, s), mode='bilinear', align_corners=False)
        if grad is not None:
            g = F.interpolate(grad, size=(s, s), mode='bilinear', align_corners=False)
        else:
            g = None

        if s == 1:
            return feat

        k = min(self.kernel, s if s % 2 == 1 else s - 1)
        if k < 3:
            return feat
        pad = k // 2
        # unfold neighborhood
        ht_pad = F.pad(ht, (pad, pad, pad, pad), mode='replicate')
        feat_pad = F.pad(feat, (pad, pad, pad, pad), mode='replicate')
        # [B,1,s,s,k,k]
        patches_h = ht_pad.unfold(2, k, 1).unfold(3, k, 1)
        patches_f = feat_pad.unfold(2, k, 1).unfold(3, k, 1)
        center = ht.unsqueeze(-1).unsqueeze(-1)
        dh2 = (patches_h - center).pow(2)
        # spatial distance in kernel coords
        yy = torch.arange(k, device=x.device, dtype=x.dtype) - pad
        xx = torch.arange(k, device=x.device, dtype=x.dtype) - pad
        gy, gx = torch.meshgrid(yy, xx, indexing='ij')
        dist2 = (gy.pow(2) + gx.pow(2)).view(1, 1, 1, 1, k, k)
        sigma = F.softplus(self.log_sigma) + 1e-4
        w = torch.exp(-dh2 / (2 * sigma * sigma) - dist2 / (2 * self.rho * self.rho))
        if g is not None:
            # suppress cross-boundary aggregation
            w = w / (1.0 + F.softplus(self.grad_eta) * g.unsqueeze(-1).unsqueeze(-1))
        w = w / (w.sum(dim=(-1, -2), keepdim=True) + 1e-6)
        # patches_f: [B,C,s,s,k,k]
        out = (patches_f * w).sum(dim=(-1, -2))
        return out


class ScaleDynamicRouter(nn.Module):
    """Soft scale weights from geometric route features + frequency-aligned bias."""

    def __init__(self, num_scales: int, feat_ch: int = 32, init_tau: float = 2.0):
        super().__init__()
        self.num_scales = num_scales
        self.psi = nn.Conv2d(feat_ch, num_scales, 1, bias=True)
        nn.init.zeros_(self.psi.weight)
        nn.init.zeros_(self.psi.bias)
        self.log_tau = nn.Parameter(torch.log(torch.tensor(init_tau)))
        # learnable prior strengths (start small)
        self.lambda_l = nn.Parameter(torch.tensor(0.5))
        self.lambda_h = nn.Parameter(torch.tensor(0.5))
        self.lambda_g = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        e_route: torch.Tensor,
        priors: torch.Tensor,
        uniform: bool = False,
    ) -> torch.Tensor:
        """
        priors: [B,8,H,W] with indices [elev, low, high_e, grad, ...]
        Returns alpha [B,N,H,W]
        """
        n = self.num_scales
        if uniform:
            return e_route.new_full((e_route.shape[0], n, e_route.shape[2], e_route.shape[3]), 1.0 / n)

        logits = self.psi(e_route)  # [B,N,H,W]
        # frequency-aligned bias
        p_low = priors[:, 1:2]
        p_high = priors[:, 2:3]
        p_grad = priors[:, 3:4]
        # normalize to [0,1]-ish per-sample
        def _norm(t):
            tmin = t.amin(dim=(-2, -1), keepdim=True)
            tmax = t.amax(dim=(-2, -1), keepdim=True)
            return (t - tmin) / (tmax - tmin + 1e-6)

        p_low, p_high, p_grad = _norm(p_low), _norm(p_high), _norm(p_grad)
        t = torch.linspace(0, 1, n, device=e_route.device, dtype=e_route.dtype).view(1, n, 1, 1)
        bias = (
            self.lambda_l * t * p_low
            + self.lambda_h * (1.0 - t) * p_high
            + self.lambda_g * (1.0 - t) * p_grad
        )
        tau = F.softplus(self.log_tau) + 1e-3
        return torch.softmax((logits + bias) / tau, dim=1)


class GeoDSPP(nn.Module):
    """
    Geometry-aware Dense Spatial Pyramid Pooling.

    Replaces equal-weight AdaptiveAvgPool DSPP when ndsm is provided.
    """

    def __init__(
        self,
        in_chs: int,
        dim: int,
        pool_scales: Sequence[int],
        prior_ch: int = 32,
        use_purify: bool = True,
        use_routing: bool = True,
        use_affinity_pool: bool = True,
        lowpass_scale: int = 4,
    ):
        super().__init__()
        self.pool_scales = list(pool_scales)
        self.pool_len = len(self.pool_scales)
        self.use_purify = use_purify
        self.use_routing = use_routing
        self.use_affinity_pool = use_affinity_pool

        self.purify = RGBGuidedFreqPurify(lowpass_scale=lowpass_scale) if use_purify else None
        self.prior_bank = GeometricPriorBank(out_ch=prior_ch)
        self.router = ScaleDynamicRouter(num_scales=self.pool_len, feat_ch=prior_ch)
        self.in_chs = in_chs
        self.dim = dim

        self.affinity_pools = nn.ModuleList()
        n = self.pool_len
        for i, s in enumerate(self.pool_scales):
            # coarse scales (large t) use low-pass height
            t = i / max(1, n - 1)
            self.affinity_pools.append(
                HeightAffinityPool(
                    kernel=3 if s <= 9 else 5,
                    sigma=0.12 + 0.1 * t,
                    use_low=t >= 0.5,
                )
            )

    def _fallback_avg(self, x: torch.Tensor, scale: int) -> torch.Tensor:
        return F.adaptive_avg_pool2d(x, output_size=(max(1, scale), max(1, scale)))

    @staticmethod
    def _branch_proj(pool_layers: nn.ModuleList, i: int) -> nn.Module:
        # branch0: Sequential(ConvBNReLU, Pool); others: Sequential(Pool, ConvBNReLU)
        return pool_layers[i][0] if i == 0 else pool_layers[i][1]

    def forward(
        self,
        x: torch.Tensor,
        pool_layers: nn.ModuleList,
        ndsm: Optional[torch.Tensor] = None,
        rgb: Optional[torch.Tensor] = None,
        disable_routing: bool = False,
        disable_affinity: bool = False,
    ) -> torch.Tensor:
        """
        x: deep feature [B,C,H,W]
        pool_layers: classic DSPP ModuleList (provides shared ConvBNReLU projections)
        returns concat [x; branch_1; ...; branch_n] same layout as original DSPP
        """
        b, _, h, w = x.shape
        if ndsm is None:
            outs = [x]
            for i, s in enumerate(self.pool_scales):
                proj = self._branch_proj(pool_layers, i)
                if i == 0 and s == 1:
                    p = F.adaptive_avg_pool2d(proj(x), 1)
                else:
                    p = proj(self._fallback_avg(x, s))
                p = F.interpolate(p, size=(h, w), mode='bilinear', align_corners=False)
                outs.append(p)
            return torch.cat(outs, dim=1)

        if ndsm.dim() == 3:
            ndsm = ndsm.unsqueeze(1)
        if ndsm.shape[-2:] != (h, w):
            ndsm_x = F.interpolate(ndsm, size=(h, w), mode='bilinear', align_corners=False)
        else:
            ndsm_x = ndsm
        rgb_x = None
        if rgb is not None:
            rgb_x = F.interpolate(rgb, size=(h, w), mode='bilinear', align_corners=False) if rgb.shape[-2:] != (h, w) else rgb

        if self.purify is not None and self.use_purify:
            h_tilde, h_low, h_high = self.purify(ndsm_x, rgb_x)
        else:
            h_tilde = ndsm_x
            h_low = lowpass(h_tilde, 4)
            h_high = h_tilde - h_low

        e_route, e_pool, priors = self.prior_bank(h_tilde, h_low, h_high)
        _ = e_pool
        grad = priors[:, 3:4]

        alpha = self.router(
            e_route,
            priors,
            uniform=(disable_routing or not self.use_routing),
        )

        branches: List[torch.Tensor] = []
        for i, s in enumerate(self.pool_scales):
            proj = self._branch_proj(pool_layers, i)
            use_aff = self.use_affinity_pool and (not disable_affinity)
            if use_aff:
                # original order: first branch projects then pools to 1; others pool then project
                if i == 0 and s == 1:
                    px = proj(x)
                    p = self.affinity_pools[i](px, h_tilde, h_low, grad, out_size=1)
                else:
                    p = self.affinity_pools[i](x, h_tilde, h_low, grad, out_size=s)
                    p = proj(p)
            else:
                if i == 0 and s == 1:
                    p = F.adaptive_avg_pool2d(proj(x), 1)
                else:
                    p = proj(self._fallback_avg(x, s))
            p = F.interpolate(p, size=(h, w), mode='bilinear', align_corners=False)
            p = p * alpha[:, i:i + 1]
            branches.append(p)

        return torch.cat([x] + branches, dim=1)
