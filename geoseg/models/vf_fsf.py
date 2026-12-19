"""VF-FSF: Vegetation-Focused Frequency Split–Fusion (P1).

M1: FFT nested dual-window → L/M/H
M2: DIR experts + light SFM
M3: PFSC (train-only aux on s_M/s_H)
M4: SFM weight penalties (train-only, no extra conv)
Hang point: mid_region = deep+mid, before Dual-BGS1.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Potsdam CLASSES = (ImSurf, Building, LowVeg, Tree, Car, Clutter)
IDX_IMSURF, IDX_BUILDING, IDX_LOWVEG, IDX_TREE, IDX_CAR, IDX_CLUTTER = 0, 1, 2, 3, 4, 5


def _gn(num_ch: int, groups: int = 16) -> nn.GroupNorm:
    g = min(groups, num_ch)
    while num_ch % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, num_ch)


class BandExpert(nn.Module):
    def __init__(self, dim: int, k: int, dilation: int = 1):
        super().__init__()
        pad = dilation * (k // 2)
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            _gn(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, k, padding=pad, dilation=dilation, groups=dim, bias=False),
            _gn(dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class LightSFM(nn.Module):
    """Channel GAP/GMP gates + light spatial 1x1 → 3 band weights."""

    def __init__(self, dim: int):
        super().__init__()
        self.ch_mlp = nn.Sequential(
            nn.Conv2d(dim * 6, dim, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, 3, 1, bias=True),
        )
        self.spa = nn.Conv2d(dim * 3, 3, 1, bias=True)

    def forward(self, s_l, s_m, s_h):
        cat = torch.cat([s_l, s_m, s_h], dim=1)
        avg = F.adaptive_avg_pool2d(cat, 1)
        mx = F.adaptive_max_pool2d(cat, 1)
        ch = self.ch_mlp(torch.cat([avg, mx], dim=1))  # B,3,1,1
        spa = self.spa(cat)  # B,3,H,W
        w = torch.sigmoid(ch + spa)
        return w[:, 0:1], w[:, 1:2], w[:, 2:3]


class CoarseHead(nn.Module):
    """Predict a lightweight per-pixel semantic prior from the AFBR input."""

    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        hidden = max(8, dim // 2)
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, padding=1, bias=False),
            _gn(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, num_classes, 1, bias=True),
        )

    def forward(self, x):
        return self.net(x)


class SemanticRouter(nn.Module):
    """Route enhanced bands using semantic probabilities and band features."""

    def __init__(self, dim: int, num_classes: int):
        super().__init__()
        hidden = max(8, dim // 2)
        self.net = nn.Sequential(
            nn.Conv2d(dim * 3 + num_classes, hidden, 1, bias=False),
            _gn(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 3, 1, bias=True),
        )

    def forward(self, probs, s_l, s_m, s_h):
        logits = self.net(torch.cat([probs, s_l, s_m, s_h], dim=1))
        return torch.softmax(logits, dim=1)


class PFSCHead(nn.Module):
    def __init__(self, dim: int, proj_dim: int = 32):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, proj_dim, 1, bias=True),
        )

    def forward(self, s_m, s_h):
        return self.proj(torch.cat([s_m, s_h], dim=1))


class VFFSF(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        proj_dim: int = 32,
        use_pfsc_head: bool = True,
        residual_mode: str = "gamma",
        ifft_mode: str = "abs",
        use_sbr: bool = False,
        soft_mask: bool = False,
        soft_transition: float = 0.1,
        num_classes: int = 6,
        residual_init_std: float = 0.0,
        residual_gate_init: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        # residual_mode: "gamma" | "clamp_beta" | "signed_tanh"
        self.residual_mode = str(residual_mode or "gamma")
        # ifft_mode: "abs" (legacy) | "real" (keep signed iFFT, avoid abs-only phase loss)
        self.ifft_mode = str(ifft_mode or "abs")
        self.use_sbr = bool(use_sbr)
        self.soft_mask = bool(soft_mask)
        self.soft_transition = float(soft_transition)
        self.residual_init_std = max(0.0, float(residual_init_std))
        self.residual_gate_init = float(residual_gate_init)
        if self.soft_mask and self.soft_transition <= 0:
            raise ValueError("soft_transition must be positive when soft_mask=True")
        self.ramp_factor = 1.0
        rdim = max(2, dim // 8)
        self.awm = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, rdim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(rdim, 4, 1, bias=True),
        )
        self.expert_l = BandExpert(dim, 7)
        self.expert_m = BandExpert(dim, 5)
        self.expert_h = BandExpert(dim, 3, dilation=2)
        self.sfm = LightSFM(dim)
        self.coarse_head = CoarseHead(dim, num_classes) if self.use_sbr else None
        self.semantic_router = SemanticRouter(dim, num_classes) if self.use_sbr else None
        self.out_proj = nn.Conv2d(dim, dim, 1, bias=True)
        if self.residual_init_std > 0:
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=self.residual_init_std)
        else:
            nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.gamma0 = nn.Parameter(torch.full((1,), self.residual_gate_init))
        self.beta = nn.Parameter(torch.full((1,), self.residual_gate_init))

        self.use_pfsc_head = use_pfsc_head
        self.pfsc = PFSCHead(dim, proj_dim=proj_dim) if use_pfsc_head else None
        self.last_aux = {}

    def set_ramp_factor(self, factor: float):
        """Set residual injection strength without changing checkpoint state."""
        self.ramp_factor = max(0.0, min(1.0, float(factor)))

    def _shift(self, x):
        _, _, h, w = x.shape
        return torch.roll(x, shifts=(h // 2, w // 2), dims=(-2, -1))

    def _unshift(self, x):
        _, _, h, w = x.shape
        return torch.roll(x, shifts=(-(h // 2), -(w // 2)), dims=(-2, -1))

    def _nested_masks(self, b, h, w, rh_in, rw_in, rh_out, rw_out, device, dtype):
        """rh_*/rw_* : [B] in (0,1)."""
        yy = torch.arange(h, device=device, dtype=dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        xx = torch.arange(w, device=device, dtype=dtype).view(1, 1, 1, w).expand(b, 1, h, w)
        cy = (h - 1) * 0.5
        cx = (w - 1) * 0.5
        # half sizes
        hi = (h * 0.5 * rh_in).view(b, 1, 1, 1).clamp(min=1.0)
        wi = (w * 0.5 * rw_in).view(b, 1, 1, 1).clamp(min=1.0)
        ho = (h * 0.5 * rh_out).view(b, 1, 1, 1).clamp(min=1.0)
        wo = (w * 0.5 * rw_out).view(b, 1, 1, 1).clamp(min=1.0)
        if not self.soft_mask:
            m_l = ((yy - cy).abs() <= hi) & ((xx - cx).abs() <= wi)
            m_out = ((yy - cy).abs() <= ho) & ((xx - cx).abs() <= wo)
            m_m = m_out & (~m_l)
            m_h = ~m_out
            return m_l.to(dtype), m_m.to(dtype), m_h.to(dtype)

        transition = min(self.soft_transition, 0.999)

        def raised_cosine_box(hh, ww):
            radius = torch.maximum((yy - cy).abs() / hh, (xx - cx).abs() / ww)
            phase = ((radius - (1.0 - transition)) / (2.0 * transition)).clamp(0.0, 1.0)
            return 0.5 * (1.0 + torch.cos(math.pi * phase))

        m_l = raised_cosine_box(hi, wi)
        m_out = raised_cosine_box(ho, wo)
        # Nested low-pass windows guarantee non-negative complementary bands.
        m_l = torch.minimum(m_l, m_out)
        m_m = m_out - m_l
        m_h = 1.0 - m_out
        return m_l, m_m, m_h

    def _ifft_band(self, spec, mask):
        # spec: complex B,C,H,W ; mask: B,1,H,W
        masked = spec * mask
        spatial = torch.fft.ifft2(self._unshift(masked), norm='ortho')
        if self.ifft_mode == 'real':
            return torch.real(spatial)
        return torch.abs(spatial)

    def forward(self, x):
        b, c, h, w = x.shape
        # AWM-2 ratios
        raw = self.awm(x).view(b, 4)
        ratios = torch.sigmoid(raw)
        rh_in, rw_in, dh, dw = ratios[:, 0], ratios[:, 1], ratios[:, 2], ratios[:, 3]
        rh_out = rh_in + dh * (1.0 - rh_in)
        rw_out = rw_in + dw * (1.0 - rw_in)

        fft = torch.fft.fft2(x, norm='ortho')
        spec = self._shift(fft)
        m_l, m_m, m_h = self._nested_masks(
            b, h, w, rh_in, rw_in, rh_out, rw_out, x.device, x.dtype
        )
        f_l = self._ifft_band(spec, m_l)
        f_m = self._ifft_band(spec, m_m)
        f_h = self._ifft_band(spec, m_h)

        s_l = self.expert_l(f_l)
        s_m = self.expert_m(f_m)
        s_h = self.expert_h(f_h)
        coarse_logits = None
        coarse_probs = None
        router_weights = None
        if self.use_sbr:
            coarse_logits = self.coarse_head(x)
            coarse_probs = torch.softmax(coarse_logits, dim=1)
            router_weights = self.semantic_router(coarse_probs, s_l, s_m, s_h)
            w_l, w_m, w_h = router_weights.split(1, dim=1)
        else:
            w_l, w_m, w_h = self.sfm(s_l, s_m, s_h)
        f_sfm = w_l * s_l + w_m * s_m + w_h * s_h
        delta = self.out_proj(f_sfm)
        if self.residual_mode == "clamp_beta":
            # FreDNet-style soft residual: limit perturbation amplitude to [0, 1]
            residual = torch.clamp(self.beta * delta, 0.0, 1.0)
        elif self.residual_mode == "signed_tanh":
            # Preserve enhancement and suppression while bounding perturbations.
            residual = torch.tanh(self.beta * delta)
        else:
            residual = self.gamma0 * delta
        out = x + self.ramp_factor * residual

        aux = {
            'w_l': w_l,
            'w_m': w_m,
            'w_h': w_h,
            'rh_in': rh_in.detach(),
            'rw_in': rw_in.detach(),
            'rh_out': rh_out.detach(),
            'rw_out': rw_out.detach(),
            'r_base': ((rh_in + rw_in) * 0.5),
        }
        if coarse_logits is not None:
            aux['coarse_logits'] = coarse_logits
            aux['coarse_probs'] = coarse_probs
            aux['router_weights'] = router_weights
        if self.training and self.pfsc is not None:
            aux['z'] = self.pfsc(s_m, s_h)
            aux['s_m'] = s_m
            aux['s_h'] = s_h
        self.last_aux = aux
        return out


def _erode_mask(mask: torch.Tensor, k: int = 3) -> torch.Tensor:
    """mask: [B,H,W] bool/float → eroded bool."""
    x = mask.float().unsqueeze(1)
    eroded = 1.0 - F.max_pool2d(1.0 - x, kernel_size=k, stride=1, padding=k // 2)
    return eroded.squeeze(1) > 0.5


def vf_fsf_pfsc_loss(
    z: torch.Tensor,
    mask: torch.Tensor,
    margin: float = 0.75,
    min_pixels: int = 32,
    erode_k: int = 3,
    ignore_index: int = 6,
) -> torch.Tensor:
    """Pixel-wise frequency signature contrast (batch centers).

    z: [B,Cz,H,W], mask: [B,H,W] full-res or same as z.
    """
    if z is None:
        return torch.zeros((), device=mask.device)
    _, _, hz, wz = z.shape
    if mask.shape[-2:] != (hz, wz):
        mask_ds = F.interpolate(
            mask.unsqueeze(1).float(), size=(hz, wz), mode='nearest'
        ).squeeze(1).long()
    else:
        mask_ds = mask.long()

    valid = mask_ds != ignore_index
    tree = (mask_ds == IDX_TREE) & valid
    low = (mask_ds == IDX_LOWVEG) & valid
    if erode_k and erode_k > 1:
        tree = _erode_mask(tree, erode_k)
        low = _erode_mask(low, erode_k)

    n_t, n_l = int(tree.sum()), int(low.sum())
    if n_t < min_pixels or n_l < min_pixels:
        return z.sum() * 0.0

    # [N, Cz]
    z_perm = z.permute(0, 2, 3, 1)
    zt = z_perm[tree]
    zl = z_perm[low]
    c_t = zt.mean(dim=0)
    c_l = zl.mean(dim=0)

    # push tree toward c_t away from c_l
    d_tt = (zt - c_t).norm(dim=-1)
    d_tl = (zt - c_l).norm(dim=-1)
    loss_t = F.relu(margin - d_tl + d_tt).mean()

    d_ll = (zl - c_l).norm(dim=-1)
    d_lt = (zl - c_t).norm(dim=-1)
    loss_l = F.relu(margin - d_lt + d_ll).mean()
    return 0.5 * (loss_t + loss_l)


def vf_fsf_sfm_penalty_loss(
    w_m: torch.Tensor,
    w_h: torch.Tensor,
    mask: torch.Tensor,
    ignore_index: int = 6,
    erode_k: int = 1,
) -> torch.Tensor:
    """L_sup: mean w_H on Clutter; L_act: mean (1-w_M) on Tree."""
    if w_m is None or w_h is None:
        return torch.zeros((), device=mask.device)
    _, _, h, w = w_m.shape
    if mask.shape[-2:] != (h, w):
        mask_ds = F.interpolate(
            mask.unsqueeze(1).float(), size=(h, w), mode='nearest'
        ).squeeze(1).long()
    else:
        mask_ds = mask.long()

    valid = mask_ds != ignore_index
    clutter = (mask_ds == IDX_CLUTTER) & valid
    tree = (mask_ds == IDX_TREE) & valid
    if erode_k and erode_k > 1:
        clutter = _erode_mask(clutter, erode_k)
        tree = _erode_mask(tree, erode_k)

    loss = w_m.sum() * 0.0
    if clutter.any():
        loss = loss + w_h[:, 0][clutter].mean()
    if tree.any():
        loss = loss + (1.0 - w_m[:, 0][tree]).mean()
    return loss


def vf_fsf_band_reg(r_base: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Encourage r_base away from 0/1: -mean(r*(1-r))."""
    if r_base is None:
        return torch.zeros((), device='cpu')
    r = r_base.clamp(eps, 1.0 - eps)
    return - (r * (1.0 - r)).mean()


def vf_fsf_router_entropy_loss(
    router_weights: torch.Tensor,
    eps: float = 1e-8,
    normalize: bool = True,
) -> torch.Tensor:
    """Mean pixel-wise router entropy; minimizing it encourages decisive routing."""
    if router_weights is None:
        return torch.zeros((), device='cpu')
    probs = router_weights.clamp_min(eps)
    entropy = -(probs * probs.log()).sum(dim=1).mean()
    if normalize and router_weights.shape[1] > 1:
        entropy = entropy / math.log(router_weights.shape[1])
    return entropy
