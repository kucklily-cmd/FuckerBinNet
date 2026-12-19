import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import timm
from timm.models import load_checkpoint
from mamba_ssm import Mamba

from geoseg.models.ndsm_fusion import NDSMFusionHead
from geoseg.models.structured_pool import (
    AsymmetricGridPool,
    RegionStructureContext,
)


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels),
            nn.ReLU6()
        )


class ConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBN, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels)
        )


class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super(Conv, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2)
        )


class SeparableConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                 norm_layer=nn.BatchNorm2d):
        super(SeparableConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            norm_layer(in_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU6()
        )


class SeparableConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1,
                 norm_layer=nn.BatchNorm2d):
        super(SeparableConvBN, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            norm_layer(out_channels),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )


class SeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1):
        super(SeparableConv, self).__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, dilation=dilation,
                      padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=in_channels, bias=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )


class MambaLayer(nn.Module):
    def __init__(self, in_chs=512, dim=128, d_state=16, d_conv=4, expand=2, last_feat_size=16,
                 hgb_k=None, hgb_pool_size=32, hgb_init_scale=1e-3, use_btc=False):
        super().__init__()
        self.use_btc = bool(use_btc)
        pool_scales = self.generate_arithmetic_sequence(1, last_feat_size, last_feat_size // 4)
        self.pool_len = len(pool_scales)
        self.hgb = None
        self.pool_layers = nn.ModuleList()
        self.pool_layers.append(nn.Sequential(
                    ConvBNReLU(in_chs, dim, kernel_size=1),
                    nn.AdaptiveAvgPool2d(1)
                    ))
        for pool_scale in pool_scales[1:]:
            self.pool_layers.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(pool_scale),
                    ConvBNReLU(in_chs, dim, kernel_size=1)
                    ))
        scan = Mamba(
            d_model=dim*self.pool_len+in_chs,  # Model dimension d_model
            d_state=d_state,  # SSM state expansion factor
            d_conv=d_conv,  # Local convolution width
            expand=expand # Block expansion factor
        )
        if self.use_btc:
            from geoseg.models.boundary_transition_mamba import BoundaryDeltaHead, ConditionedMamba
            self.mamba = ConditionedMamba(scan)
            self.delta_head = BoundaryDeltaHead()
        else:
            self.mamba = scan
            self.delta_head = None
        if hgb_k is not None:
            self.hgb = HyperGraphResidual(dim=dim*self.pool_len+in_chs, k=hgb_k,
                                          pool_size=hgb_pool_size, init_scale=hgb_init_scale)

    def _boundary_dt(self, boundary_prob, height, width):
        from geoseg.models.boundary_transition_mamba import boundary_crossing_along_scan
        if boundary_prob.shape[-2:] != (height, width):
            boundary_prob = F.interpolate(
                boundary_prob, size=(height, width), mode='bilinear', align_corners=False
            )
        if boundary_prob.shape[1] != 1:
            boundary_prob = boundary_prob.mean(dim=1, keepdim=True)
        crossing = boundary_crossing_along_scan(boundary_prob, 'forward')
        return self.delta_head(crossing)

    def forward(self, x, boundary_prob=None): # B, C, H, W
        res = x
        B, C, H, W = res.shape
        ppm_out = [res]
        for p in self.pool_layers:
            pool_out = p(x)
            pool_out = F.interpolate(pool_out, (H, W), mode='bilinear', align_corners=False)
            ppm_out.append(pool_out)
        x = torch.cat(ppm_out, dim=1)
        hgb_res = self.hgb(x) if self.hgb is not None else 0
        _, chs, _, _ = x.shape
        x = rearrange(x, 'b c h w -> b (h w) c', b=B, c=chs, h=H, w=W)
        if self.use_btc:
            d_dt = None if boundary_prob is None else self._boundary_dt(boundary_prob, H, W)
            x = self.mamba(x, d_dt=d_dt)
        else:
            x = self.mamba(x)
        x = x.transpose(2, 1).view(B, chs, H, W)
        x = x + hgb_res
        return x

    def generate_arithmetic_sequence(self, start, stop, step):
        sequence = []
        for i in range(start, stop, step):
            sequence.append(i)
        return sequence


class ConvFFN(nn.Module):
    def __init__(self, in_ch=128, hidden_ch=512, out_ch=128, drop=0.):
        super(ConvFFN, self).__init__()
        self.conv = ConvBNReLU(in_ch, in_ch, kernel_size=3)
        self.fc1 = Conv(in_ch, hidden_ch, kernel_size=1)
        self.act = nn.GELU()
        self.fc2 = Conv(hidden_ch, out_ch, kernel_size=1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.conv(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)

        return x


class Block(nn.Module):
    def __init__(self, in_chs=512, dim=128, hidden_ch=512, out_ch=128, drop=0.1, d_state=16,
                 d_conv=4, expand=2, last_feat_size=16, hgb_k=None, hgb_pool_size=32,
                 hgb_init_scale=1e-3, use_btc=False, use_scheme_b_split=False, use_esdf=False,
                 esdf_use_fdu=True, esdf_use_dar=True, esdf_use_env=True, esdf_use_sgb=True):
        super(Block, self).__init__()
        self.use_esdf = bool(use_esdf)
        self.use_btc = bool(use_btc) and not self.use_esdf
        self.last_esdf_aux = None
        self.last_btc_feat = None
        self.dspp = None
        self.esdf = None
        self.scheme_b_split = None
        self.scheme_b_lf = None
        self.scheme_b_h = None
        self.scheme_b_fuse = None
        if self.use_esdf:
            from geoseg.models.esdf import DSPP, ESDF
            self.dspp = DSPP(in_chs=in_chs, dim=dim, last_feat_size=last_feat_size)
            mamba_ch = self.dspp.out_ch
            self.esdf = ESDF(
                ch=mamba_ch, d_state=d_state, d_conv=d_conv, expand=expand,
                use_fdu=esdf_use_fdu, use_dar=esdf_use_dar,
                use_env=esdf_use_env, use_sgb=esdf_use_sgb,
            )
            self.mamba = None
        else:
            self.mamba = MambaLayer(in_chs=in_chs, dim=dim, d_state=d_state, d_conv=d_conv,
                                    expand=expand, last_feat_size=last_feat_size, hgb_k=hgb_k,
                                    hgb_pool_size=hgb_pool_size, hgb_init_scale=hgb_init_scale,
                                    use_btc=self.use_btc)
            mamba_ch = dim * self.mamba.pool_len + in_chs
            if use_scheme_b_split:
                from geoseg.models.dual_branch_split import PFSM
                from geoseg.models.high_freq_branch import HSNF
                from geoseg.models.low_freq_branch import LowFreqSemanticBranch
                from geoseg.models.region_edge_fusion import REIFM
                self.scheme_b_split = PFSM(in_chs)
                self.scheme_b_lf = LowFreqSemanticBranch(in_chs, mamba_ch)
                self.scheme_b_h = HSNF(in_chs, mamba_ch)
                self.scheme_b_fuse = REIFM(mamba_ch)
        self.conv_ffn = ConvFFN(in_ch=mamba_ch, hidden_ch=hidden_ch, out_ch=out_ch, drop=drop)

    def forward(self, x, boundary_prob=None):
        self.last_esdf_aux = None
        self.last_btc_feat = None
        if self.esdf is not None:
            ctx = self.dspp(x)
            x, self.last_esdf_aux = self.esdf(ctx)
        elif self.scheme_b_split is not None:
            f_l, f_h = self.scheme_b_split(x)
            y_l = self.scheme_b_lf.fuse_skip(f_l, self.mamba(self.scheme_b_lf.prepare(f_l)))
            y_h = self.scheme_b_h(f_h)
            x = self.scheme_b_fuse(y_l, y_h)
        else:
            x = self.mamba(x, boundary_prob=boundary_prob) if self.use_btc else self.mamba(x)
            self.last_btc_feat = x if self.use_btc else None
        x = self.conv_ffn(x)
        return x


class DirectionalBoundaryExtractor(nn.Module):
    """
    Multi-orientation gradient encoder.

    Replaces the isotropic high-frequency detail ``boundary - avgpool(boundary)``
    with learnable, Sobel-initialised directional gradients, so the boundary stream
    explicitly encodes edge orientation. This protects axis-aligned / structured
    boundaries (Building, Car, ImSurf) that an isotropic Laplacian-style operator
    cannot distinguish from unoriented high-frequency noise.

    Returns:
        detail: (b, dim, h, w) direction-fused signed detail (replaces boundary_detail)
        mag:    (b, dim, h, w) per-channel directional gradient magnitude
                (replaces boundary_detail.abs())
    """

    _ORIENTED_SOBEL = {
        0: [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],        # vertical edges (x-grad)
        90: [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],        # horizontal edges (y-grad)
        45: [[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0], [-2.0, -1.0, 0.0]],        # diagonal
        135: [[-2.0, -1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 2.0]],       # anti-diagonal
    }

    def __init__(self, dim, num_directions=4, groups=8):
        super().__init__()
        self.dim = dim
        self.num_directions = num_directions
        self.dir_conv = nn.Conv2d(dim, dim * num_directions, kernel_size=3,
                                  padding=1, groups=dim, bias=False)
        self._init_oriented_sobel()
        g = groups if dim % groups == 0 else 1
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * num_directions, dim, kernel_size=1, bias=False),
            nn.GroupNorm(g, dim),
            nn.GELU(),
        )

    def _init_oriented_sobel(self):
        angles = list(self._ORIENTED_SOBEL.keys())[:self.num_directions]
        with torch.no_grad():
            weight = self.dir_conv.weight  # (dim*num_directions, 1, 3, 3), grouped by channel
            for c in range(self.dim):
                for d, angle in enumerate(angles):
                    kernel = torch.tensor(self._ORIENTED_SOBEL[angle])
                    weight[c * self.num_directions + d, 0] = kernel / 8.0

    def forward(self, boundary):
        b, c, h, w = boundary.shape
        resp = self.dir_conv(boundary)                       # (b, c*D, h, w)
        resp_d = resp.view(b, c, self.num_directions, h, w)  # group order is c*D + d
        mag = torch.sqrt((resp_d ** 2).sum(dim=2) + 1e-6)    # (b, c, h, w)
        detail = self.fuse(resp)                             # (b, c, h, w)
        return detail, mag


class ClassPrototypeBank(nn.Module):
    """
    Purified, EMA-stabilised class prototypes producing the ``s_proto`` boundary cue.

    A boundary pixel is, in feature space, a point that is almost equally close to
    two (or three) *clean class interiors*. This bank estimates that ambiguity.

    Design choices, each fixing a concrete failure of the previous proto-routed
    variant (mIoU 0.8668, -0.0021, gains only on the non-scored Clutter class):

    * Front classes only (``num_classes`` excludes Clutter) — capacity is not spent
      on the non-scored class.
    * Prototypes are updated ONLY from GT-eroded class interiors, so they encode
      clean intra-class semantics rather than edges / shadows / mosaic seams.
    * A per-class min-pixel guard skips tiny, unstable updates (protects Car).
    * Update is a non-gradient EMA buffer (like BN running stats) → the forward used
      at train and test time is identical; ``target`` only refreshes the buffer.
    * A warmup window keeps ``s_proto = 0`` until prototypes are populated, so the
      OHEM baseline is never disturbed early in training.
    * Intra-class compactness / inter-class separation are encouraged by an InfoNCE
      feature->prototype loss (gradient flows to features; the prototype is a
      stop-grad target), NOT by prototype routing inside the forward path.
    """

    def __init__(self, dim, num_classes=5, momentum=0.99, min_pixels=32,
                 erode_kernel=3, warmup_steps=1000, tau=0.1):
        super().__init__()
        self.dim = dim
        self.num_classes = num_classes
        self.momentum = momentum
        self.min_pixels = min_pixels
        self.erode_kernel = erode_kernel
        self.warmup_steps = warmup_steps
        self.tau = tau
        self.register_buffer('prototypes', F.normalize(torch.randn(num_classes, dim), dim=-1))
        self.register_buffer('proto_count', torch.zeros(num_classes))
        self.register_buffer('step', torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _interior_mask(self, mask_k):
        # interior = every pixel in the k x k neighbourhood belongs to class k
        k = self.erode_kernel
        eroded = F.avg_pool2d(mask_k, kernel_size=k, stride=1, padding=k // 2)
        return (eroded >= 1.0 - 1e-6).float()

    @torch.no_grad()
    def _downsample_target(self, target, h, w):
        tgt = target.float().unsqueeze(1)
        tgt = F.interpolate(tgt, size=(h, w), mode='nearest')
        return tgt.squeeze(1).long()

    @torch.no_grad()
    def update(self, region, target):
        if target is None:
            return
        b, c, h, w = region.shape
        tgt = self._downsample_target(target, h, w)
        feat = F.normalize(region.detach(), dim=1)
        for k in range(self.num_classes):
            mask_k = (tgt == k).float().unsqueeze(1)
            sel = self._interior_mask(mask_k).squeeze(1) > 0.5
            if int(sel.sum().item()) < self.min_pixels:
                continue
            feat_k = feat.permute(0, 2, 3, 1)[sel]   # (N, C)
            center = F.normalize(feat_k.mean(dim=0), dim=0)
            if self.proto_count[k] <= 0:
                self.prototypes[k].copy_(center)
            else:
                updated = self.momentum * self.prototypes[k] + (1.0 - self.momentum) * center
                self.prototypes[k].copy_(F.normalize(updated, dim=0))
            self.proto_count[k] += 1

    @torch.no_grad()
    def increment_step(self):
        self.step += 1

    def _ready(self):
        return int((self.proto_count > 0).sum().item())

    def _sims(self, region):
        f = F.normalize(region, dim=1)
        p = F.normalize(self.prototypes, dim=1)
        return torch.einsum('bchw,kc->bkhw', f, p)

    def ambiguity_cue(self, region):
        ready = self._ready()
        b, _, h, w = region.shape
        if ready < 2 or int(self.step.item()) < self.warmup_steps:
            return region.new_zeros(b, 1, h, w)
        with torch.no_grad():
            sim = self._sims(region)
            valid = (self.proto_count > 0).view(1, -1, 1, 1)
            sim = sim.masked_fill(valid <= 0, -1.0)
            d = 1.0 - sim
            prob = F.softmax(-d / self.tau, dim=1)
            entropy = -(prob * (prob + 1e-6).log()).sum(dim=1, keepdim=True)
            s_entropy = entropy / math.log(max(ready, 2))
            d_sorted, _ = torch.sort(d, dim=1)
            d1, d2 = d_sorted[:, 0:1], d_sorted[:, 1:2]
            s_margin = 1.0 - (d2 - d1) / (d2 + 1e-6)
            s_proto = (0.6 * s_entropy + 0.4 * s_margin).clamp(0.0, 1.0)
        return s_proto

    def contrastive_loss(self, region, target):
        ready = self._ready()
        if target is None or ready < 2 or int(self.step.item()) < self.warmup_steps:
            return region.sum() * 0.0
        b, c, h, w = region.shape
        tgt = self._downsample_target(target, h, w)
        valid_pix = torch.zeros_like(tgt, dtype=torch.bool)
        for k in range(self.num_classes):
            if self.proto_count[k] <= 0:
                continue
            mask_k = (tgt == k).float().unsqueeze(1)
            interior = self._interior_mask(mask_k).squeeze(1) > 0.5
            valid_pix |= interior & (tgt == k)
        if int(valid_pix.sum().item()) < self.min_pixels:
            return region.sum() * 0.0
        sim = self._sims(region) / self.tau          # gradient flows to region only
        logits = sim.permute(0, 2, 3, 1)[valid_pix]  # (N, K)
        labels = tgt[valid_pix]                       # (N,)
        return F.cross_entropy(logits, labels)


class BoundaryConfidenceHead(nn.Module):
    """
    Scheme-A soft boundary confidence: fuse cues into conf in [0, 1].

    Cues:
      s_mag      - high-frequency magnitude (necessary but not sufficient)
      s_dir      - directional consistency (suppresses texture)
      s_contrast - bilateral region semantic contrast (suppresses mosaic/shadow)
      s_thin     - thin-ridge structure (suppresses blob noise)
      s_smooth   - bilateral local-variance difference (helps LowVeg/Tree)
      s_proto    - (optional) class-prototype ambiguity (near 2-3 class interiors)
    """

    _ORIENTED_SOBEL = DirectionalBoundaryExtractor._ORIENTED_SOBEL

    def __init__(self, dim, num_directions=4, use_proto_cue=False):
        super().__init__()
        self.dim = dim
        self.num_directions = num_directions
        self.use_proto_cue = use_proto_cue
        self.dir_conv = nn.Conv2d(
            dim, dim * num_directions, kernel_size=3, padding=1, groups=dim, bias=False
        )
        self._init_oriented_sobel()
        in_cues = 6 if use_proto_cue else 5
        self.conf_head = nn.Sequential(
            nn.Conv2d(in_cues, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1, bias=True),
        )
        # Conservative init: conf ~ 0.12 at start, do not disrupt OHEM baseline.
        nn.init.constant_(self.conf_head[-1].bias, -2.0)

    def _init_oriented_sobel(self):
        angles = list(self._ORIENTED_SOBEL.keys())[: self.num_directions]
        with torch.no_grad():
            weight = self.dir_conv.weight
            for c in range(self.dim):
                for d, angle in enumerate(angles):
                    kernel = torch.tensor(self._ORIENTED_SOBEL[angle])
                    weight[c * self.num_directions + d, 0] = kernel / 8.0

    @staticmethod
    def _normalize_map(x, eps=1e-6):
        return x / (x.amax(dim=(-2, -1), keepdim=True) + eps)

    def _cue_mag(self, boundary):
        smooth_b = F.avg_pool2d(boundary, kernel_size=3, stride=1, padding=1)
        detail = boundary - smooth_b
        s_mag = detail.abs().mean(dim=1, keepdim=True)
        return self._normalize_map(s_mag), detail

    def _cue_dir(self, boundary):
        b, c, h, w = boundary.shape
        resp = self.dir_conv(boundary)
        resp_d = resp.view(b, c, self.num_directions, h, w).abs()
        dir_energy = resp_d.mean(dim=1)  # (b, d, h, w)
        main_dir = dir_energy.argmax(dim=1, keepdim=True)
        main_resp = torch.gather(dir_energy, 1, main_dir)
        total_resp = dir_energy.sum(dim=1, keepdim=True) + 1e-6
        s_dir = main_resp / total_resp
        return self._normalize_map(s_dir)

    @staticmethod
    def _cue_contrast(region):
        region_smooth = F.avg_pool2d(region, kernel_size=7, stride=1, padding=3)
        diff_h = (region_smooth[:, :, :, 1:] - region_smooth[:, :, :, :-1]).abs()
        diff_h = diff_h.mean(dim=1, keepdim=True)
        diff_h = F.pad(diff_h, (0, 1, 0, 0))
        diff_v = (region_smooth[:, :, 1:, :] - region_smooth[:, :, :-1, :]).abs()
        diff_v = diff_v.mean(dim=1, keepdim=True)
        diff_v = F.pad(diff_v, (0, 0, 0, 1))
        s_contrast = torch.max(diff_h, diff_v)
        return BoundaryConfidenceHead._normalize_map(s_contrast)

    @staticmethod
    def _cue_thin(s_mag):
        is_peak_h = (s_mag >= F.max_pool2d(s_mag, kernel_size=(1, 3), stride=1, padding=(0, 1))).float()
        is_peak_v = (s_mag >= F.max_pool2d(s_mag, kernel_size=(3, 1), stride=1, padding=(1, 0))).float()
        s_thin = torch.max(is_peak_h, is_peak_v) * s_mag
        return BoundaryConfidenceHead._normalize_map(s_thin)

    @staticmethod
    def _cue_smooth(region):
        local_mean = F.avg_pool2d(region, kernel_size=5, stride=1, padding=2)
        local_sq_mean = F.avg_pool2d(region * region, kernel_size=5, stride=1, padding=2)
        local_var = (local_sq_mean - local_mean * local_mean).clamp(min=0)
        local_var_map = local_var.mean(dim=1, keepdim=True)
        var_left = F.pad(local_var_map[:, :, :, :-1], (1, 0, 0, 0))
        var_right = F.pad(local_var_map[:, :, :, 1:], (0, 1, 0, 0))
        s_smooth = (var_left - var_right).abs()
        return BoundaryConfidenceHead._normalize_map(s_smooth)

    def forward(self, region, boundary, extra_cue=None):
        s_mag, detail = self._cue_mag(boundary)
        s_dir = self._cue_dir(boundary)
        s_contrast = self._cue_contrast(region)
        s_thin = self._cue_thin(s_mag)
        s_smooth = self._cue_smooth(region)
        cue_list = [s_mag, s_dir, s_contrast, s_thin, s_smooth]
        if self.use_proto_cue:
            if extra_cue is None:
                extra_cue = s_mag.new_zeros(s_mag.shape)
            cue_list.append(extra_cue)
        cues = torch.cat(cue_list, dim=1)
        conf = torch.sigmoid(self.conf_head(cues))
        return conf, detail


class RegionBoundaryChannelGraph(nn.Module):
    """
    Conservative boundary-guided refinement.

    The previous version globally transferred boundary channels into the region stream,
    which helped tiny/noisy classes but hurt large-region consistency. This variant
    keeps the update local to high-frequency boundary responses and applies it to the
    fused decoder feature with a very small learnable residual scale.
    """
    def __init__(self, dim, pool_size=16, hidden_ratio=2, init_scale=1e-3, dropout=0.05,
                 use_directional_boundary=False, num_directions=4,
                 use_boundary_confidence=False, use_prototype_cue=False,
                 proto_num_classes=5, proto_momentum=0.99, proto_min_pixels=32,
                 proto_warmup_steps=1000, proto_tau=0.1,
                 sim_mode='cosine', sim_tau=1.0, sim_per_channel_tau=False,
                 sim_alpha=0.5, sim_sigma=1.0, sim_metric_rank=16,
                 sim_edge_mlp_hidden=32, sim_sinkhorn_iters=3, sim_sinkhorn_eps=0.1,
                 pool_mode='avg', interact_mode='cross'):
        super().__init__()
        hidden_dim = max(dim // hidden_ratio, 32)
        self.pool_size = pool_size
        if interact_mode not in ('cross', 'region', 'boundary', 'bidirect'):
            raise ValueError(f'unknown interact_mode: {interact_mode}')
        self.interact_mode = interact_mode
        self.grid_pool = AsymmetricGridPool(dim, mode=pool_mode)
        self.use_boundary_confidence = use_boundary_confidence
        self.sim_mode = sim_mode
        self.sim_per_channel_tau = sim_per_channel_tau
        self.sim_sinkhorn_iters = sim_sinkhorn_iters
        # Prototype cue rides on the confidence head; it is meaningless without it.
        self.use_prototype_cue = use_prototype_cue and use_boundary_confidence
        groups = 8 if dim % 8 == 0 else 1
        self.directional = (
            DirectionalBoundaryExtractor(dim, num_directions=num_directions, groups=groups)
            if use_directional_boundary else None
        )
        self.conf_head = (
            BoundaryConfidenceHead(dim, num_directions=num_directions,
                                   use_proto_cue=self.use_prototype_cue)
            if use_boundary_confidence else None
        )
        self.prototype_bank = (
            ClassPrototypeBank(dim, num_classes=proto_num_classes, momentum=proto_momentum,
                               min_pixels=proto_min_pixels, warmup_steps=proto_warmup_steps,
                               tau=proto_tau)
            if self.use_prototype_cue else None
        )
        self.last_proto_loss = None

        def conv_gn_act(in_ch, out_ch, kernel_size=1):
            padding = kernel_size // 2
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
                nn.GroupNorm(groups if out_ch % groups == 0 else 1, out_ch),
                nn.GELU(),
            )

        self.region_proj = conv_gn_act(dim, dim, kernel_size=1)
        self.boundary_proj = conv_gn_act(dim, dim, kernel_size=1)
        if not use_boundary_confidence:
            self.edge_gate = nn.Sequential(
                conv_gn_act(dim * 2, dim, kernel_size=1),
                nn.Conv2d(dim, 1, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.edge_gate = None
        self.q_norm = nn.LayerNorm(dim)
        self.k_norm = nn.LayerNorm(dim)
        self.v_norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        # Similarity replacements: keep default cosine path unchanged.
        self.sim_log_tau = nn.Parameter(torch.log(torch.tensor(float(sim_tau))))
        self.sim_log_sigma = nn.Parameter(torch.log(torch.tensor(float(sim_sigma))))
        self.sim_alpha = nn.Parameter(torch.tensor(float(sim_alpha)))
        self.sim_sinkhorn_log_eps = nn.Parameter(torch.log(torch.tensor(float(sim_sinkhorn_eps))))
        self.sim_channel_tau = (
            nn.Parameter(torch.ones(1, dim, 1) * float(sim_tau))
            if sim_per_channel_tau else None
        )
        self.sim_bilinear_w = nn.Parameter(torch.eye(dim))
        rank = max(1, min(int(sim_metric_rank), dim))
        self.sim_metric_l = nn.Parameter(torch.randn(dim, rank) * 0.01)
        self.sim_edge_mlp = nn.Sequential(
            nn.Linear(4, sim_edge_mlp_hidden),
            nn.GELU(),
            nn.Linear(sim_edge_mlp_hidden, 1),
        )
        self.sim_gat_q = nn.Linear(dim, dim, bias=False)
        self.sim_gat_k = nn.Linear(dim, dim, bias=False)
        self.sim_proto_gain = nn.Parameter(torch.tensor(0.0))
        self.out_proj = nn.Sequential(
            conv_gn_act(dim, hidden_dim, kernel_size=1),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False),
        )
        self.res_gate = nn.Sequential(
            conv_gn_act(dim * 3, dim, kernel_size=1),
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout2d(dropout)
        self.gamma = nn.Parameter(torch.ones(1) * init_scale)
        # Region→Boundary residual; 0-init so bidirect starts as original cross.
        self.gamma_b = nn.Parameter(torch.zeros(1)) if interact_mode == 'bidirect' else None
        if self.edge_gate is not None:
            nn.init.constant_(self.edge_gate[-2].bias, -2.0)
        nn.init.constant_(self.res_gate[-2].bias, -3.0)

    @staticmethod
    def _safe_positive(log_x, min_val=1e-4):
        return F.softplus(log_x) + min_val

    @staticmethod
    def _pairwise_l2_sq(q, k):
        # q, k: (b, c, n)
        n = max(int(q.shape[-1]), 1)
        q_sq = (q * q).sum(dim=-1, keepdim=True) / n
        k_sq = (k * k).sum(dim=-1).unsqueeze(1) / n
        cross = torch.matmul(q, k.transpose(-2, -1)) / n
        return (q_sq + k_sq - 2 * cross).clamp_min(0.0)

    def _sinkhorn(self, logits):
        eps = self._safe_positive(self.sim_sinkhorn_log_eps)
        mat = torch.exp(logits / eps)
        for _ in range(max(int(self.sim_sinkhorn_iters), 1)):
            mat = mat / (mat.sum(dim=-1, keepdim=True) + 1e-6)
            mat = mat / (mat.sum(dim=-2, keepdim=True) + 1e-6)
        return mat

    def _compute_channel_attn(self, q, k, extra_cue=None):
        # q, k: (b, c, n)
        q_norm = F.normalize(q, dim=-1)
        k_norm = F.normalize(k, dim=-1)
        cosine = torch.matmul(q_norm, k_norm.transpose(-2, -1))
        scale = q.shape[-1] ** -0.5
        mode = self.sim_mode

        if mode == 'cosine':
            logits = cosine * scale
            return logits.softmax(dim=-1)

        if mode == 'scaled_cosine':
            if self.sim_channel_tau is not None:
                tau = self.sim_channel_tau.abs().clamp_min(1e-3)
                logits = cosine / tau
            else:
                tau = self._safe_positive(self.sim_log_tau)
                logits = cosine / tau
            return logits.softmax(dim=-1)

        if mode == 'cos_l2':
            alpha = torch.sigmoid(self.sim_alpha)
            sigma2 = self._safe_positive(self.sim_log_sigma) ** 2
            l2_sq = self._pairwise_l2_sq(q, k)
            logits = alpha * cosine - (1.0 - alpha) * (l2_sq / sigma2)
            return logits.softmax(dim=-1)

        if mode == 'bilinear':
            q_mix = torch.einsum('dc,bcn->bdn', self.sim_bilinear_w, q)
            q_mix = F.normalize(q_mix, dim=-1)
            logits = torch.matmul(q_mix, k_norm.transpose(-2, -1))
            return logits.softmax(dim=-1)

        if mode == 'mahalanobis':
            metric = torch.matmul(self.sim_metric_l, self.sim_metric_l.transpose(0, 1))
            q_mix = torch.einsum('dc,bcn->bdn', metric, q)
            k_mix = torch.einsum('dc,bcn->bdn', metric, k)
            sigma2 = self._safe_positive(self.sim_log_sigma) ** 2
            logits = -self._pairwise_l2_sq(q_mix, k_mix) / sigma2
            return logits.softmax(dim=-1)

        if mode == 'rbf':
            sigma2 = self._safe_positive(self.sim_log_sigma) ** 2
            logits = -self._pairwise_l2_sq(q, k) / (2.0 * sigma2)
            return torch.exp(logits) / (torch.exp(logits).sum(dim=-1, keepdim=True) + 1e-6)

        if mode == 'edge_mlp':
            l2_sq = self._pairwise_l2_sq(q, k)
            q_mag = torch.sqrt((q * q).mean(dim=-1, keepdim=True) + 1e-6)
            k_mag = torch.sqrt((k * k).mean(dim=-1).unsqueeze(1) + 1e-6)
            feat = torch.stack([cosine, l2_sq, q_mag.expand_as(cosine), k_mag.expand_as(cosine)], dim=-1)
            logits = self.sim_edge_mlp(feat).squeeze(-1)
            return logits.softmax(dim=-1)

        if mode == 'gatv2':
            q_ctx = self.sim_gat_q(q.mean(dim=-1))
            k_ctx = self.sim_gat_k(k.mean(dim=-1))
            logits = F.leaky_relu(q_ctx.unsqueeze(-1) + k_ctx.unsqueeze(-2), negative_slope=0.2)
            logits = logits + cosine
            return logits.softmax(dim=-1)

        if mode == 'prototype_aware':
            logits = cosine * scale
            if extra_cue is not None:
                proto_bias = extra_cue.mean(dim=(-1, -2, -3), keepdim=True)
                logits = logits * (1.0 + self.sim_proto_gain * proto_bias.view(-1, 1, 1))
            return logits.softmax(dim=-1)

        if mode == 'sinkhorn_ot':
            return self._sinkhorn(cosine * scale)

        raise ValueError(f'Unknown sim_mode: {mode}')

    def _channel_message(self, q_src, k_src, v_src, extra_cue=None):
        q = self.q(self.q_norm(q_src)).transpose(1, 2)
        k = self.k(self.k_norm(k_src)).transpose(1, 2)
        v = self.v(self.v_norm(v_src)).transpose(1, 2)
        attn = self._compute_channel_attn(q, k, extra_cue=extra_cue)
        return torch.matmul(attn, v).transpose(1, 2).contiguous()

    def forward(self, region, boundary, target=None, boundary_prior=None):
        if region.shape != boundary.shape:
            raise ValueError('RegionBoundaryChannelGraph expects equal-shape region and boundary maps')
        b, c, h, w = region.shape
        graph_h = min(h, self.pool_size)
        graph_w = min(w, self.pool_size)

        if self.use_boundary_confidence:
            extra_cue = None
            self.last_proto_loss = None
            if self.prototype_bank is not None:
                if self.training:
                    self.prototype_bank.update(region, target)
                    self.prototype_bank.increment_step()
                    self.last_proto_loss = self.prototype_bank.contrastive_loss(region, target)
                extra_cue = self.prototype_bank.ambiguity_cue(region)
            conf, boundary_detail = self.conf_head(region, boundary, extra_cue=extra_cue)
            boundary_detail_mag = boundary_detail.abs()
            edge = conf
            boundary_enhanced = boundary * conf + conf * boundary_detail
        else:
            # Boundary detail: directional gradients (orientation-aware) when enabled,
            # otherwise the original isotropic high-frequency residual.
            if self.directional is not None:
                boundary_detail, boundary_detail_mag = self.directional(boundary)
            else:
                smooth_boundary = F.avg_pool2d(boundary, kernel_size=3, stride=1, padding=1)
                boundary_detail = boundary - smooth_boundary
                boundary_detail_mag = boundary_detail.abs()
            edge = self.edge_gate(torch.cat([boundary, boundary_detail_mag], dim=1))
            boundary_enhanced = boundary + edge * boundary_detail

        region_map = self.region_proj(region)
        boundary_map = self.boundary_proj(boundary_enhanced)
        if graph_h != h or graph_w != w or self.grid_pool.mode != 'avg':
            region_graph, boundary_graph = self.grid_pool(
                region_map, boundary_map, (graph_h, graph_w))
        else:
            region_graph = region_map
            boundary_graph = boundary_map

        region_tokens = region_graph.flatten(2).transpose(1, 2).contiguous()
        boundary_tokens = boundary_graph.flatten(2).transpose(1, 2).contiguous()
        extra = extra_cue if self.use_boundary_confidence else None
        #   region   — intra-region C×C
        #   boundary — intra-boundary C×C
        #   cross    — Q=region, K/V=boundary (small-paper BGS)
        #   bidirect — Region→Boundary then Boundary→Region (thesis fusion balance)
        if self.interact_mode == 'region':
            refined_tokens = self._channel_message(region_tokens, region_tokens, region_tokens, extra)
        elif self.interact_mode == 'boundary':
            refined_tokens = self._channel_message(boundary_tokens, boundary_tokens, boundary_tokens, extra)
        elif self.interact_mode == 'bidirect':
            b_delta = self._channel_message(boundary_tokens, region_tokens, region_tokens)
            boundary_tokens = boundary_tokens + self.gamma_b * b_delta
            refined_tokens = self._channel_message(
                region_tokens, boundary_tokens, boundary_tokens, extra)
        else:
            refined_tokens = self._channel_message(
                region_tokens, boundary_tokens, boundary_tokens, extra)
        refined = refined_tokens.transpose(1, 2).reshape(b, c, graph_h, graph_w)
        if graph_h != h or graph_w != w:
            refined = F.interpolate(refined, size=(h, w), mode='bilinear', align_corners=False)
        refined = self.out_proj(refined)

        residual_gate = self.res_gate(torch.cat([region, boundary, (region - boundary).abs()], dim=1))
        if boundary_prior is not None:
            if boundary_prior.shape[-2:] != (h, w):
                boundary_prior = F.interpolate(
                    boundary_prior, size=(h, w), mode='bilinear', align_corners=False)
            if boundary_prior.shape[1] != edge.shape[1]:
                boundary_prior = boundary_prior.mean(dim=1, keepdim=True)
            edge = edge * boundary_prior.clamp(0.0, 1.0)
        return region + self.gamma * edge * residual_gate * self.dropout(refined)


class Decoder(nn.Module):
    """
    Dual-BGS cascade (when graph_at_mid_level=True):

        Encoder scales (Swin backbone, out_indices):
          x0 = 1/4 shallow   (richest spatial detail)
          x1 = 1/8 mid       (optional; skipped when use_x0_boundary)
          x3 = 1/32 deep     (deepest semantic; user docs may call this "x4")

        BGS #1 (region_boundary_graph) at 1/8:
          mid_boundary = mid_conv(x1)  OR  x0_to_mid(x0)
          mid_region   = deep_to_mid(x3) + mid_boundary
          mid_region   = BGS1(mid_region, mid_boundary)

        BGS #2 (x0_cascade_graph) at 1/4 — optional cascade:
          cascade_region = mid_to_shallow(mid_region)   # BGS1 output, NOT x3+x0 fuse
          x0_boundary    = pre_conv(x0)
          fused          = BGS2(cascade_region, x0_boundary)

        Fallback without BGS2: fused = cascade_region + x0_boundary
    """
    def __init__(self, encoder_channels=(64, 128, 256, 512), decoder_channels=128, num_classes=6,
                 last_feat_size=16, use_region_boundary_graph=False, graph_pool_size=32, graph_init_scale=0.05,
                 graph_at_mid_level=True, use_shallow_region_boundary_graph=False, shallow_graph_pool_size=48,
                 shallow_graph_init_scale=5e-4, use_x0_cascade_graph=False, x0_cascade_graph_pool_size=48,
                 x0_cascade_graph_init_scale=5e-4, use_boundary_head=False,
                 use_directional_boundary=False, num_directions=4,
                 use_mid_bgs=True,
                 use_x0_boundary=False, use_boundary_confidence=False,
                 use_prototype_cue=False, proto_num_classes=5, proto_momentum=0.99,
                 proto_min_pixels=32, proto_warmup_steps=1000, proto_tau=0.1,
                 sim_mode='cosine', sim_tau=1.0, sim_per_channel_tau=False,
                 sim_alpha=0.5, sim_sigma=1.0, sim_metric_rank=16,
                 sim_edge_mlp_hidden=32, sim_sinkhorn_iters=3, sim_sinkhorn_eps=0.1,
                 ndsm_fusion_mode='none', ndsm_use_raw_dsm=False, ndsm_use_gate=True,
                 use_egss=False, egss_elev_ch=32, egss_use_height_gate=True,
                 egss_scan_mode='single', egss_mod_b=True, egss_mod_c=True,
                 egss_cue_mode='all',
                 use_rsap=False, rsap_pool_mode='rsap',
                 graph_interact_mode='cross',
                 use_scheme_b_split=False,
                 use_btc=False,
                 use_esdf=False, use_bcm=False,
                 use_hwde_bypass=False,
                 esdf_use_fdu=True, esdf_use_dar=True, esdf_use_env=True, esdf_use_sgb=True,
                 esdf_semantic_kernel=7, esdf_semantic_mode='local',
                 esdf_version='v2', esdf_stage='semantic',
                 esdf_position='mid', use_dual_stream=False, use_apem=False):
        super().__init__()
        if esdf_position not in ('mid', 'deep'):
            raise ValueError(f'esdf_position must be mid|deep, got {esdf_position!r}')
        if use_esdf and esdf_position == 'deep':
            raise ValueError(
                'legacy deep ESDF is disabled because it replaces the pretrained b3 Mamba; '
                'use esdf_position="mid" for baseline-preserving ESDF-V2'
            )
        self.esdf_position = esdf_position
        esdf_deep = bool(use_esdf) and esdf_position == 'deep'
        self.use_egss = use_egss and not esdf_deep
        self.use_esdf = bool(use_esdf)
        self.use_btc = bool(use_btc) and not self.use_esdf
        self.use_bcm = bool(use_bcm)
        self.use_hwde_bypass = bool(use_hwde_bypass)
        self.last_btc_feat = None
        self.last_esdf_aux = None
        graph_pool_mode = rsap_pool_mode if use_rsap else 'avg'
        graph_interact_mode = graph_interact_mode or 'cross'
        self.mid_rsap = RegionStructureContext(decoder_channels) if use_rsap else None
        self.use_region_boundary_graph = use_region_boundary_graph
        self.use_mid_bgs = bool(use_mid_bgs)
        # Keep the 1/8→1/4 Dual-BGS pipeline if either BGS1 or BGS2 is on.
        # x0-only ablation: use_mid_bgs=False, use_x0_cascade_graph=True.
        self.graph_at_mid_level = graph_at_mid_level and (
            (use_region_boundary_graph and self.use_mid_bgs) or use_x0_cascade_graph
        )
        # use_x0_boundary: when True and graph_at_mid_level, the 1/8 boundary stream is built
        # from x0 (stride-2 conv, richest edge detail) instead of x1 (Swin stage-1 semantics).
        # x1 is then not required and backbone out_indices can omit it.
        self.use_x0_boundary = use_x0_boundary and self.graph_at_mid_level
        # Boundary head only makes sense together with the mid-level region-boundary graph,
        # because it supervises the same 1/8 boundary stream that feeds the graph.
        self.use_boundary_head = use_boundary_head and self.graph_at_mid_level and self.use_mid_bgs
        use_shallow_region_boundary_graph = (
            use_shallow_region_boundary_graph and self.graph_at_mid_level
        )
        # BGS2: x0 boundary stream interacts with BGS1 output (cascade), not x3+x0 pre-fusion.
        use_x0_cascade_graph = use_x0_cascade_graph and self.graph_at_mid_level
        self.use_x0_cascade_graph = use_x0_cascade_graph
        if self.use_egss:
            from geoseg.models.egss_mamba import EGSSBlock
            self.b3 = EGSSBlock(
                in_chs=encoder_channels[-1], dim=decoder_channels, last_feat_size=last_feat_size,
                elev_ch=egss_elev_ch, use_height_gate=egss_use_height_gate,
                scan_mode=egss_scan_mode, mod_b=egss_mod_b, mod_c=egss_mod_c,
                cue_mode=egss_cue_mode,
            )
        else:
            self.b3 = Block(
                in_chs=encoder_channels[-1], dim=decoder_channels, last_feat_size=last_feat_size,
                use_btc=self.use_btc,
                use_scheme_b_split=use_scheme_b_split and not esdf_deep,
                use_esdf=esdf_deep,
                esdf_use_fdu=esdf_use_fdu, esdf_use_dar=esdf_use_dar,
                esdf_use_env=esdf_use_env, esdf_use_sgb=esdf_use_sgb,
            )
        self.pre_conv = ConvBNReLU(encoder_channels[0], decoder_channels)
        if esdf_deep:
            from geoseg.models.esdf import DeepSemanticFusion
            skip_ch = encoder_channels[1] if len(encoder_channels) >= 3 else encoder_channels[0]
            self.deep_fuse = DeepSemanticFusion(
                ch_deep=encoder_channels[-1], ch_skip=skip_ch, out_ch=encoder_channels[-1],
            )
        else:
            self.deep_fuse = None
        self.btc_prior = (
            nn.Conv2d(encoder_channels[1], 1, kernel_size=3, padding=1)
            if self.use_btc else None
        )
        self.up_conv = nn.Sequential(ConvBNReLU(decoder_channels, decoder_channels),
                                     nn.Upsample(scale_factor=2),
                                     ConvBNReLU(decoder_channels, decoder_channels),
                                     nn.Upsample(scale_factor=2),
                                     ConvBNReLU(decoder_channels, decoder_channels),
                                     nn.Upsample(scale_factor=2))

        if self.graph_at_mid_level:
            self.deep_to_mid = nn.Sequential(ConvBNReLU(decoder_channels, decoder_channels),
                                             nn.Upsample(scale_factor=2),
                                             ConvBNReLU(decoder_channels, decoder_channels),
                                             nn.Upsample(scale_factor=2))
            if self.use_x0_boundary:
                # Downsample x0 (1/4, richest edge detail) to 1/8 with a stride-2 conv.
                # This replaces mid_conv(x1) and provides a true boundary signal to RBCG.
                self.x0_to_mid = nn.Sequential(
                    ConvBNReLU(encoder_channels[0], decoder_channels, stride=2),
                    ConvBNReLU(decoder_channels, decoder_channels),
                )
                self.mid_conv = None
            else:
                if len(encoder_channels) < 3:
                    raise ValueError('Mid-level boundary graph requires backbone features at 1/4, 1/8, and 1/32 scales')
                self.x0_to_mid = None
                self.mid_conv = ConvBNReLU(encoder_channels[1], decoder_channels)
            if self.use_mid_bgs:
                self.region_boundary_graph = RegionBoundaryChannelGraph(
                    decoder_channels, pool_size=graph_pool_size, init_scale=graph_init_scale,
                    use_directional_boundary=use_directional_boundary, num_directions=num_directions,
                    use_boundary_confidence=use_boundary_confidence,
                    use_prototype_cue=use_prototype_cue, proto_num_classes=proto_num_classes,
                    proto_momentum=proto_momentum, proto_min_pixels=proto_min_pixels,
                    proto_warmup_steps=proto_warmup_steps, proto_tau=proto_tau,
                    sim_mode=sim_mode, sim_tau=sim_tau, sim_per_channel_tau=sim_per_channel_tau,
                    sim_alpha=sim_alpha, sim_sigma=sim_sigma, sim_metric_rank=sim_metric_rank,
                    sim_edge_mlp_hidden=sim_edge_mlp_hidden,
                    sim_sinkhorn_iters=sim_sinkhorn_iters, sim_sinkhorn_eps=sim_sinkhorn_eps,
                    pool_mode=graph_pool_mode,
                    interact_mode=graph_interact_mode,
                )
            else:
                self.region_boundary_graph = None
            self.mid_to_shallow = nn.Sequential(ConvBNReLU(decoder_channels, decoder_channels),
                                                nn.Upsample(scale_factor=2))
            if use_x0_cascade_graph:
                # BGS #2: region = BGS1 output (1/4), boundary = pre_conv(x0).
                self.x0_cascade_graph = RegionBoundaryChannelGraph(
                    decoder_channels,
                    pool_size=x0_cascade_graph_pool_size,
                    init_scale=x0_cascade_graph_init_scale,
                    sim_mode=sim_mode, sim_tau=sim_tau, sim_per_channel_tau=sim_per_channel_tau,
                    sim_alpha=sim_alpha, sim_sigma=sim_sigma, sim_metric_rank=sim_metric_rank,
                    sim_edge_mlp_hidden=sim_edge_mlp_hidden,
                    sim_sinkhorn_iters=sim_sinkhorn_iters, sim_sinkhorn_eps=sim_sinkhorn_eps,
                    pool_mode=graph_pool_mode,
                    interact_mode=graph_interact_mode,
                )
                self.shallow_region_boundary_graph = None
            elif use_shallow_region_boundary_graph:
                # Legacy: RBCG on pre-fused (x3 + boundary) — superseded by use_x0_cascade_graph.
                self.x0_cascade_graph = None
                self.shallow_region_boundary_graph = RegionBoundaryChannelGraph(
                    decoder_channels,
                    pool_size=shallow_graph_pool_size,
                    init_scale=shallow_graph_init_scale,
                    sim_mode=sim_mode, sim_tau=sim_tau, sim_per_channel_tau=sim_per_channel_tau,
                    sim_alpha=sim_alpha, sim_sigma=sim_sigma, sim_metric_rank=sim_metric_rank,
                    sim_edge_mlp_hidden=sim_edge_mlp_hidden,
                    sim_sinkhorn_iters=sim_sinkhorn_iters, sim_sinkhorn_eps=sim_sinkhorn_eps,
                    pool_mode=graph_pool_mode,
                    interact_mode=graph_interact_mode,
                )
            else:
                self.x0_cascade_graph = None
                self.shallow_region_boundary_graph = None
        elif self.use_region_boundary_graph:
            # Original 1/4 path: upsample deep features, refine with x0 boundary, then fuse.
            self.deep_to_mid = None
            self.mid_conv = None
            self.mid_to_shallow = None
            self.x0_cascade_graph = None
            self.shallow_region_boundary_graph = None
            self.region_boundary_graph = RegionBoundaryChannelGraph(
                decoder_channels, pool_size=graph_pool_size, init_scale=graph_init_scale,
                use_directional_boundary=use_directional_boundary, num_directions=num_directions,
                use_boundary_confidence=use_boundary_confidence,
                sim_mode=sim_mode, sim_tau=sim_tau, sim_per_channel_tau=sim_per_channel_tau,
                sim_alpha=sim_alpha, sim_sigma=sim_sigma, sim_metric_rank=sim_metric_rank,
                sim_edge_mlp_hidden=sim_edge_mlp_hidden,
                sim_sinkhorn_iters=sim_sinkhorn_iters, sim_sinkhorn_eps=sim_sinkhorn_eps,
                pool_mode=graph_pool_mode,
                interact_mode=graph_interact_mode,
            )
        else:
            self.deep_to_mid = None
            self.mid_conv = None
            self.region_boundary_graph = None
            self.mid_to_shallow = None
            self.x0_cascade_graph = None
            self.shallow_region_boundary_graph = None

        self.use_dual_stream = bool(use_dual_stream)
        if self.use_dual_stream and not (
            self.graph_at_mid_level and self.use_mid_bgs and not self.use_x0_boundary
            and not use_x0_cascade_graph and self.region_boundary_graph is not None
        ):
            raise ValueError('dual stream needs the 1/8 mid-BGS pipeline with x1 and no x0 cascade graph')

        if self.use_bcm and self.use_dual_stream:
            from geoseg.models.esdf import SupervisedBCM
            self.bcm_mid = SupervisedBCM(decoder_channels)
            self.bcm_shallow = None
        elif self.use_bcm:
            if esdf_version == 'v6':
                from geoseg.models.esdf import SupervisedBCM
                self.bcm_mid = SupervisedBCM(decoder_channels) if self.use_mid_bgs else None
                self.bcm_shallow = SupervisedBCM(decoder_channels)
            else:
                from geoseg.models.esdf import BCM
                self.bcm_mid = BCM(decoder_channels) if self.use_mid_bgs else None
                self.bcm_shallow = BCM(decoder_channels) if self.use_x0_cascade_graph else None
        else:
            self.bcm_mid = None
            self.bcm_shallow = None
        self.last_bcm_edge_logits = []

        if self.use_hwde_bypass:
            from geoseg.models.esdf import HWDEBypass
            self.hwde_bypass = HWDEBypass(
                in_ch=3, x0_ch=encoder_channels[0], out_ch=decoder_channels
            )
        else:
            self.hwde_bypass = None

        if self.use_dual_stream:
            self.boundary_down = ConvBNReLU(decoder_channels, decoder_channels, stride=2)
            self.boundary_to_shallow = nn.Sequential(ConvBNReLU(decoder_channels, decoder_channels),
                                                     nn.Upsample(scale_factor=2))
            self.dual_gate = nn.Conv2d(decoder_channels * 2, decoder_channels, 1)
            self.sem_aux_head = nn.Sequential(ConvBNReLU(decoder_channels, decoder_channels // 2),
                                              Conv(decoder_channels // 2, num_classes, kernel_size=1))
        else:
            self.boundary_down = None
            self.boundary_to_shallow = None
            self.dual_gate = None
            self.sem_aux_head = None
        self.last_sem_aux_logits = None

        self.apem = None
        if use_apem:
            if not self.use_dual_stream:
                raise ValueError('APEM residual expects the dual-stream decoder')
            from geoseg.models.class_prototype_residual import ClassPrototypeResidual
            self.apem = ClassPrototypeResidual(decoder_channels, num_classes)

        if self.use_esdf and esdf_position == 'mid':
            if not self.graph_at_mid_level:
                raise ValueError('esdf_position=mid needs the 1/8 mid-level BGS pipeline')
            if esdf_version == 'v6':
                from geoseg.models.esdf import ESDFV6LowHigh
                self.esdf_mid = ESDFV6LowHigh(decoder_channels)
            elif esdf_version == 'v5':
                from geoseg.models.esdf import ESDFV5
                self.esdf_mid = ESDFV5(
                    decoder_channels, stage=esdf_stage, use_fdu=esdf_use_fdu
                )
            elif esdf_version == 'v4':
                if esdf_stage == 'semantic':
                    from geoseg.models.esdf import ESDFV4A
                    self.esdf_mid = ESDFV4A(decoder_channels)
                elif esdf_stage == 'dual':
                    from geoseg.models.esdf import ESDFV4B
                    self.esdf_mid = ESDFV4B(decoder_channels)
                elif esdf_stage == 'canonical':
                    from geoseg.models.esdf import ESDFV4R
                    self.esdf_mid = ESDFV4R(decoder_channels)
                elif esdf_stage == 'spatial':
                    from geoseg.models.esdf import ESDFV4S
                    self.esdf_mid = ESDFV4S(decoder_channels)
                elif esdf_stage == 'boundary':
                    from geoseg.models.esdf import ESDFV4G
                    self.esdf_mid = ESDFV4G(decoder_channels)
                elif esdf_stage == 'mixture':
                    from geoseg.models.esdf import ESDFV4M
                    self.esdf_mid = ESDFV4M(decoder_channels)
                else:
                    raise ValueError(f'unknown ESDF-V4 stage: {esdf_stage!r}')
            elif esdf_version == 'v3':
                from geoseg.models.esdf import ESDFV3
                self.esdf_mid = ESDFV3(decoder_channels, stage=esdf_stage)
            elif esdf_version == 'v2':
                from geoseg.models.esdf import ESDFR
                self.esdf_mid = ESDFR(
                    decoder_channels, use_fdu=esdf_use_fdu, use_dar=esdf_use_dar,
                    use_env=esdf_use_env, use_sgb=esdf_use_sgb,
                    semantic_kernel=esdf_semantic_kernel,
                    semantic_mode=esdf_semantic_mode,
                )
            else:
                raise ValueError(f'unknown esdf_version: {esdf_version!r}')
        else:
            self.esdf_mid = None

        self.head = nn.Sequential(ConvBNReLU(decoder_channels, decoder_channels // 2),
                                  nn.Upsample(scale_factor=2, mode='bilinear'),
                                  ConvBNReLU(decoder_channels // 2, decoder_channels // 2),
                                  nn.Upsample(scale_factor=2, mode='bilinear'),
                                  Conv(decoder_channels // 2, num_classes, kernel_size=1))

        if self.use_boundary_head:
            self.boundary_head = nn.Sequential(
                ConvBNReLU(decoder_channels, decoder_channels // 2, kernel_size=3),
                Conv(decoder_channels // 2, 1, kernel_size=1),
            )
        else:
            self.boundary_head = None

        self.ndsm_fusion_mode = ndsm_fusion_mode
        self.ndsm_fusion = (
            NDSMFusionHead(
                mode=ndsm_fusion_mode,
                feat_ch=decoder_channels,
                use_raw_dsm=ndsm_use_raw_dsm,
                use_gate=ndsm_use_gate,
            )
            if ndsm_fusion_mode and ndsm_fusion_mode != 'none' else None
        )
        self.last_pre_head_feat = None

        self.apply(self._init_weights)
        self._restore_structured_inits()

    def forward(self, x0, x3, x1=None, target=None, ndsm=None, img=None):
        self.last_esdf_aux = None
        self.last_btc_feat = None
        self.last_bcm_edge_logits = []
        self.last_sem_aux_logits = None
        if self.deep_fuse is not None:
            skip = x1 if x1 is not None else x0
            x3 = self.deep_fuse(x3, skip)
        if self.use_egss:
            x3 = self.b3(x3, ndsm=ndsm)
        elif self.use_btc:
            if x1 is None:
                raise ValueError('BTC requires the 1/8 feature as the shared boundary prior')
            boundary_prob = torch.sigmoid(self.btc_prior(x1))
            x3 = self.b3(x3, boundary_prob=boundary_prob)
            self.last_btc_feat = self.b3.last_btc_feat
        else:
            x3 = self.b3(x3)
        if self.esdf_mid is None:
            self.last_esdf_aux = getattr(self.b3, 'last_esdf_aux', None)
        boundary_logits = None
        if self.use_dual_stream:
            return self._forward_dual_stream(x0, x3, x1, target=target, ndsm=ndsm, img=img)
        if self.graph_at_mid_level:
            if self.use_x0_boundary:
                # Position A: downsample x0 (1/4, richest edge detail) to 1/8.
                mid_boundary = self.x0_to_mid(x0)
            else:
                if x1 is None:
                    raise ValueError('Decoder with mid-level region-boundary graph expects a 1/8 middle feature')
                mid_boundary = self.mid_conv(x1)
            mid_region_raw = self.deep_to_mid(x3)
            if self.esdf_mid is not None:
                from geoseg.models.esdf import ESDFV5, ESDFV6LowHigh
                if isinstance(self.esdf_mid, (ESDFV5, ESDFV6LowHigh)):
                    mid_region_raw, self.last_esdf_aux = self.esdf_mid(
                        mid_region_raw, detail=mid_boundary
                    )
                else:
                    mid_region_raw, self.last_esdf_aux = self.esdf_mid(mid_region_raw)
            boundary_gate = getattr(self.esdf_mid, "boundary_gate", None)
            if boundary_gate is not None and self.last_esdf_aux is not None:
                mid_boundary = boundary_gate(self.last_esdf_aux["F_e"], mid_boundary)
            if self.bcm_mid is not None:
                mid_boundary, mid_bcm_aux = self.bcm_mid(mid_region_raw, mid_boundary)
                from geoseg.models.esdf import SupervisedBCM
                if isinstance(self.bcm_mid, SupervisedBCM):
                    self.last_bcm_edge_logits.append(mid_bcm_aux)
            mid_region = mid_region_raw + mid_boundary
            if self.mid_rsap is not None:
                mid_region = self.mid_rsap(mid_region, boundary=mid_boundary)
            if self.region_boundary_graph is not None:
                mid_region = self.region_boundary_graph(mid_region, mid_boundary, target=target)
                self.last_proto_loss = getattr(self.region_boundary_graph, 'last_proto_loss', None)
            x3 = self.mid_to_shallow(mid_region)
            # Explicit boundary supervision on the 1/8 boundary stream (training only).
            if self.boundary_head is not None and self.training:
                boundary_logits = self.boundary_head(mid_boundary)
            # BGS #2 cascade at 1/4: region = BGS1 output (x3 here), boundary = pre_conv(x0).
            x0_boundary = self.pre_conv(x0)
            if self.hwde_bypass is not None and img is not None:
                x0_boundary = x0_boundary + self.hwde_bypass(img, x0=x0)
            if self.bcm_shallow is not None:
                x0_boundary, shallow_bcm_aux = self.bcm_shallow(x3, x0_boundary)
                from geoseg.models.esdf import SupervisedBCM
                if isinstance(self.bcm_shallow, SupervisedBCM):
                    self.last_bcm_edge_logits.append(shallow_bcm_aux)
            if self.x0_cascade_graph is not None:
                x = self.x0_cascade_graph(x3, x0_boundary, target=target)
            else:
                x = x3 + x0_boundary
                if self.shallow_region_boundary_graph is not None:
                    x = self.shallow_region_boundary_graph(x, x0_boundary)
            self.last_pre_head_feat = x
            if self.ndsm_fusion is not None and ndsm is not None:
                x = self.ndsm_fusion.apply_feat_fusion(x, ndsm)
            x = self.head(x)
            if boundary_logits is not None:
                boundary_logits = F.interpolate(boundary_logits, size=x.shape[-2:],
                                                mode='bilinear', align_corners=False)
                return x, boundary_logits
            return x
        elif self.region_boundary_graph is not None:
            x3 = self.up_conv(x3)
            boundary = self.pre_conv(x0)
            x3 = self.region_boundary_graph(x3, boundary)
            x = x3 + boundary
            x = self.head(x)
            if boundary_logits is not None:
                boundary_logits = F.interpolate(boundary_logits, size=x.shape[-2:],
                                                mode='bilinear', align_corners=False)
                return x, boundary_logits
            return x
        else:
            x3 = self.up_conv(x3)

        boundary = self.pre_conv(x0)
        x = x3 + boundary
        if self.shallow_region_boundary_graph is not None:
            x = self.shallow_region_boundary_graph(x, boundary)
        x = self.head(x)
        if boundary_logits is not None:
            boundary_logits = F.interpolate(boundary_logits, size=x.shape[-2:],
                                            mode='bilinear', align_corners=False)
            return x, boundary_logits
        return x

    def _forward_dual_stream(self, x0, x3, x1, target=None, ndsm=None, img=None):
        """Semantic stream (x3 -> ESDF) and boundary stream (HWDE -> BCM -> BGS), gated at 1/4.

        The boundary stream reads the semantic region as a detached query, so edge
        objectives cannot push the illumination-invariant stream to keep shadow edges.
        """
        if x1 is None:
            raise ValueError('dual stream expects the 1/8 middle feature')
        mid_boundary = self.mid_conv(x1)
        sem_mid = self.deep_to_mid(x3)
        if self.esdf_mid is not None:
            from geoseg.models.esdf import ESDFV5, ESDFV6LowHigh
            if isinstance(self.esdf_mid, (ESDFV5, ESDFV6LowHigh)):
                sem_mid, self.last_esdf_aux = self.esdf_mid(sem_mid, detail=mid_boundary)
            else:
                sem_mid, self.last_esdf_aux = self.esdf_mid(sem_mid)

        b_quarter = self.pre_conv(x0)
        if self.hwde_bypass is not None and img is not None:
            b_quarter = b_quarter + self.hwde_bypass(img, x0=x0)
        b_mid = mid_boundary + self.boundary_down(b_quarter)
        sem_ref = sem_mid.detach()
        if self.bcm_mid is not None:
            b_mid, edge_logits = self.bcm_mid(sem_ref, b_mid)
            self.last_bcm_edge_logits.append(edge_logits)
        g_mid = self.region_boundary_graph(sem_ref + b_mid, b_mid, target=target) - sem_ref
        self.last_proto_loss = getattr(self.region_boundary_graph, 'last_proto_loss', None)
        b_out = self.boundary_to_shallow(g_mid) + b_quarter

        sem_quarter = self.mid_to_shallow(sem_mid)
        freq = getattr(self, "freqfusion", None)
        if freq is not None:
            sem_quarter, b_out = freq(sem_quarter, b_out)
        gate = torch.sigmoid(self.dual_gate(torch.cat([sem_quarter, b_out], dim=1)))
        x = sem_quarter + gate * b_out
        if self.training:
            self.last_sem_aux_logits = self.sem_aux_head(sem_quarter)
        self.last_pre_head_feat = x
        if self.ndsm_fusion is not None and ndsm is not None:
            x = self.ndsm_fusion.apply_feat_fusion(x, ndsm)
        cigg = getattr(self, "cigg", None)
        if cigg is not None:
            x = x.detach() + cigg(x.detach())
            self.last_pre_head_feat = x
        lsk = getattr(self, "lsk", None)
        if lsk is not None:
            x = x.detach() + lsk(x.detach())
            self.last_pre_head_feat = x
        rcm = getattr(self, "rcm", None)
        if rcm is not None:
            x = x.detach() + rcm(x.detach())
            self.last_pre_head_feat = x
        logits = self.head(x)
        if self.apem is not None:
            logits = self.apem(self.last_pre_head_feat, logits)
        fullres = getattr(self, "fullres", None)
        if fullres is not None:
            if img is None:
                raise ValueError("full-resolution decision requires the input image")
            correction = fullres(img, self.last_pre_head_feat.detach())
            logits = logits.detach() + correction
        return logits

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _restore_structured_inits(self):
        for m in self.modules():
            if isinstance(m, (AsymmetricGridPool, RegionStructureContext)):
                m.reset_init()
            if hasattr(m, 'reset_conservative_bias'):
                m.reset_conservative_bias()


class DecoderHGB(nn.Module):
    def __init__(self, encoder_channels=(64, 128, 256, 512), decoder_channels=128,
                 num_classes=6, last_feat_size=16, hgb_k=30, hgb_pool_size=32,
                 hgb_init_scale=1e-3):
        super().__init__()
        self.b3 = Block(in_chs=encoder_channels[-1], dim=decoder_channels, last_feat_size=last_feat_size,
                        hgb_k=hgb_k, hgb_pool_size=hgb_pool_size, hgb_init_scale=hgb_init_scale)
        self.up1 = nn.Sequential(ConvBNReLU(decoder_channels, decoder_channels),
                                 nn.Upsample(scale_factor=2))
        self.up2 = nn.Sequential(ConvBNReLU(decoder_channels, decoder_channels),
                                 nn.Upsample(scale_factor=2))
        self.up3 = nn.Sequential(ConvBNReLU(decoder_channels, decoder_channels),
                                 nn.Upsample(scale_factor=2))
        self.pre_conv = ConvBNReLU(encoder_channels[0], decoder_channels)
        self.head = nn.Sequential(ConvBNReLU(decoder_channels, decoder_channels // 2),
                                  nn.Upsample(scale_factor=2, mode='bilinear'),
                                  ConvBNReLU(decoder_channels // 2, decoder_channels // 2),
                                  nn.Upsample(scale_factor=2, mode='bilinear'),
                                  Conv(decoder_channels // 2, num_classes, kernel_size=1))
        self.apply(self._init_weights)

    def forward(self, x0, x3):
        x3 = self.b3(x3)
        x3 = self.up1(x3)
        x3 = self.up2(x3)
        x3 = self.up3(x3)
        x = x3 + self.pre_conv(x0)
        x = self.head(x)
        return x

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Conv2d) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


class EfficientPyramidMamba(nn.Module):
    def __init__(self,
                 backbone_name='swsl_resnet18',
                 pretrained=True,
                 num_classes=6,
                 decoder_channels=128,
                 last_feat_size=16  # last_feat_size=input_img_size // 32
                 ):
        super().__init__()

        self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                          out_indices=(1, 4), pretrained=pretrained)
        encoder_channels = self.backbone.feature_info.channels()
        self.decoder = Decoder(encoder_channels=encoder_channels, decoder_channels=decoder_channels, num_classes=num_classes, last_feat_size=last_feat_size)

    def forward(self, x):
        x0, x3 = self.backbone(x)
        x = self.decoder(x0, x3)

        return x


class HyperGraphResidual(nn.Module):
    def __init__(self, dim, k=9, pool_size=16, init_scale=1e-3):
        super().__init__()
        self.dim = dim
        self.k = k
        self.pool_size = pool_size
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.gamma = nn.Parameter(torch.ones(1) * init_scale)

    def forward(self, x):
        channels_last = x.shape[-1] == self.dim
        if channels_last:
            feat = x.permute(0, 3, 1, 2).contiguous()
        else:
            feat = x

        B, C, H, W = feat.shape
        pool_h = H if self.pool_size is None else min(self.pool_size, H)
        pool_w = W if self.pool_size is None else min(self.pool_size, W)
        pooled = F.adaptive_avg_pool2d(feat, (pool_h, pool_w))
        nodes = pooled.flatten(2).transpose(1, 2).contiguous()
        nodes = self.norm(nodes)
        k = min(self.k, nodes.shape[1])

        with torch.no_grad():
            dist = torch.cdist(nodes.float(), nodes.float())
            knn_idx = dist.topk(k=k, dim=-1, largest=False).indices

        node_bank = nodes.unsqueeze(1).expand(-1, nodes.shape[1], -1, -1)
        gather_idx = knn_idx.unsqueeze(-1).expand(-1, -1, -1, C)
        hyperedge_feat = torch.gather(node_bank, dim=2, index=gather_idx).mean(dim=2)
        out = self.proj(hyperedge_feat)
        out = out.transpose(1, 2).reshape(B, C, pool_h, pool_w)
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)

        if channels_last:
            out = out.permute(0, 2, 3, 1).contiguous()
        return self.gamma * out


class SwinBlockWithHGB(nn.Module):
    def __init__(self, block, dim, hgb_k=9, hgb_pool_size=16, hgb_init_scale=1e-3):
        super().__init__()
        self.block = block
        self.hgb = HyperGraphResidual(dim=dim, k=hgb_k, pool_size=hgb_pool_size, init_scale=hgb_init_scale)

    def forward(self, x):
        x = self.block(x)
        return x + self.hgb(x)


class SwinStageWithHGB(nn.Module):
    def __init__(self, stage, dim, hgb_k=30, hgb_pool_size=None, hgb_init_scale=1e-3):
        super().__init__()
        self.stage = stage
        self.hgb = HyperGraphResidual(dim=dim, k=hgb_k, pool_size=hgb_pool_size, init_scale=hgb_init_scale)

    def forward(self, x):
        x = self.stage(x)
        return x + self.hgb(x)


def _get_swin_block_dim(block):
    if hasattr(block, 'dim'):
        return block.dim
    if hasattr(block, 'norm1') and hasattr(block.norm1, 'normalized_shape'):
        return block.norm1.normalized_shape[0]
    raise AttributeError('Can not infer the channel dimension of the Swin block.')


def _get_swin_stage_dim(stage):
    blocks = getattr(stage, 'blocks', None)
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        raise AttributeError('Can not infer the channel dimension of the Swin stage.')
    return _get_swin_block_dim(blocks[-1])


def _stage_value(value, stage_id):
    if value is None:
        return None
    if isinstance(value, dict):
        return value[stage_id]
    if isinstance(value, (list, tuple)):
        return value[stage_id]
    return value


def inject_hgb_to_swin(backbone, hgb_stages=(0, 1, 2, 3), hgb_k=9, hgb_pool_size=16, hgb_init_scale=1e-3):
    stage_id = 0
    injected = 0
    for module in backbone.modules():
        blocks = getattr(module, 'blocks', None)
        if not isinstance(blocks, nn.ModuleList):
            continue
        if stage_id in hgb_stages:
            stage_pool_size = _stage_value(hgb_pool_size, stage_id)
            for block_id, block in enumerate(blocks):
                if isinstance(block, SwinBlockWithHGB):
                    continue
                dim = _get_swin_block_dim(block)
                blocks[block_id] = SwinBlockWithHGB(
                    block,
                    dim=dim,
                    hgb_k=hgb_k,
                    hgb_pool_size=stage_pool_size,
                    hgb_init_scale=hgb_init_scale
                )
                injected += 1
        stage_id += 1
    return injected


def _replace_child_module(parent, child_name, new_child):
    if child_name.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(child_name)] = new_child
    else:
        setattr(parent, child_name, new_child)


def inject_hgb_to_swin_stages(backbone, hgb_stages=(0, 1, 2, 3), hgb_k=30, hgb_pool_size=None, hgb_init_scale=1e-3):
    stage_modules = []
    for name, module in backbone.named_modules():
        blocks = getattr(module, 'blocks', None)
        if isinstance(blocks, nn.ModuleList) and len(blocks) > 0:
            stage_modules.append((name, module))

    module_map = dict(backbone.named_modules())
    injected = 0
    for stage_id, (name, stage) in enumerate(stage_modules):
        if stage_id not in hgb_stages or isinstance(stage, SwinStageWithHGB):
            continue
        parent_name, child_name = name.rsplit('.', 1) if '.' in name else ('', name)
        parent = backbone if parent_name == '' else module_map[parent_name]
        stage_pool_size = _stage_value(hgb_pool_size, stage_id)
        dim = _get_swin_stage_dim(stage)
        _replace_child_module(
            parent,
            child_name,
            SwinStageWithHGB(
                stage,
                dim=dim,
                hgb_k=hgb_k,
                hgb_pool_size=stage_pool_size,
                hgb_init_scale=hgb_init_scale
            )
        )
        injected += 1
    return injected


class PyramidMamba(nn.Module):
    def __init__(self,
                 backbone_name='swin_base_patch4_window12_384.ms_in22k_ft_in1k',
                 pretrained=True,
                 num_classes=6,
                 decoder_channels=128,
                 last_feat_size=32,
                 img_size=1024,
                 weight_path=None,
                 use_region_boundary_graph=False,
                 graph_pool_size=32,
                 graph_init_scale=0.05,
                 graph_at_mid_level=True,
                 use_shallow_region_boundary_graph=False,
                 shallow_graph_pool_size=48,
                 shallow_graph_init_scale=5e-4,
                 use_x0_cascade_graph=False,
                 x0_cascade_graph_pool_size=48,
                 x0_cascade_graph_init_scale=5e-4,
                 use_mid_bgs=True,
                 use_boundary_head=False,
                 use_directional_boundary=False,
                 num_directions=4,
                 use_x0_boundary=False,
                 use_boundary_confidence=False,
                 use_prototype_cue=False,
                 proto_num_classes=5,
                 proto_momentum=0.99,
                 proto_min_pixels=32,
                 proto_warmup_steps=1000,
                 proto_tau=0.1,
                 sim_mode='cosine',
                 sim_tau=1.0,
                 sim_per_channel_tau=False,
                 sim_alpha=0.5,
                 sim_sigma=1.0,
                 sim_metric_rank=16,
                 sim_edge_mlp_hidden=32,
                 sim_sinkhorn_iters=3,
                 sim_sinkhorn_eps=0.1,
                 ndsm_fusion_mode='none',
                 ndsm_use_raw_dsm=False,
                 ndsm_use_gate=True,
                 use_egss=False,
                 egss_elev_ch=32,
                 egss_use_height_gate=True,
                 egss_scan_mode='single',
                 egss_mod_b=True,
                 egss_mod_c=True,
                 egss_cue_mode='all',
                 use_rsap=False,
                 rsap_pool_mode='rsap',
                 graph_interact_mode='cross',
                 use_scheme_b_split=False,
                 use_esdf=False,
                 use_btc=False,
                 btc_lambda=0.1,
                 btc_ignore_index=6,
                 use_bcm=False,
                 use_hwde_bypass=False,
                 esdf_use_fdu=True,
                 esdf_use_dar=True,
                 esdf_use_env=True,
                 esdf_use_sgb=True,
                 esdf_semantic_kernel=7,
                 esdf_semantic_mode='local',
                 esdf_version='v2',
                 esdf_stage='semantic',
                 esdf_lambda_c=0.1,
                 esdf_lambda_e=0.05,
                 esdf_lambda_d=0.01,
                 esdf_mu_pred=1.0,
                 esdf_position='mid',
                 use_dual_stream=False,
                 use_apem=False,
                 ):
        super().__init__()
        self._esdf_only_training = False

        use_timm_pretrained = pretrained and weight_path is None
        use_mid_graph = graph_at_mid_level and (
            (use_region_boundary_graph and use_mid_bgs) or use_x0_cascade_graph
        )
        # Position-A variant: use_x0_boundary replaces x1 with a stride-2 projection of x0,
        # so the backbone only needs to output x0 and x3 (saves memory vs. extracting x1 too).
        use_x1 = ((use_mid_graph and not use_x0_boundary) or
                  (use_esdf and not use_x0_boundary))
        out_indices = (-4, -3, -1) if use_x1 else (-4, -1)
        self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32, img_size=img_size,
                                          out_indices=out_indices, pretrained=use_timm_pretrained)
        if pretrained and weight_path is not None:
            checkpoint = torch.load(weight_path, map_location='cpu')
            state_dict = (checkpoint.get('model') or checkpoint.get('state_dict') or checkpoint) if isinstance(checkpoint, dict) else checkpoint
            backbone_state = {}
            model_state = self.backbone.state_dict()
            skipped = 0
            for key, value in state_dict.items():
                if key.startswith('module.'):
                    key = key[len('module.'):]
                if key.startswith('backbone.'):
                    key = key[len('backbone.'):]
                parts = key.split('.')
                if len(parts) >= 4 and parts[0] == 'layers' and parts[1].isdigit():
                    stage_id = int(parts[1])
                    if parts[2] == 'blocks':
                        key = '.'.join([f'layers_{stage_id}'] + parts[2:])
                    elif parts[2] == 'downsample':
                        key = '.'.join([f'layers_{stage_id + 1}'] + parts[2:])
                if key in model_state and tuple(model_state[key].shape) == tuple(value.shape):
                    backbone_state[key] = value
                else:
                    skipped += 1
            missing, unexpected = self.backbone.load_state_dict(backbone_state, strict=False)
            print(f'Loaded local PyramidMamba backbone weights from {weight_path}: '
                  f'{len(backbone_state)} tensors loaded, {skipped} skipped, '
                  f'{len(missing)} missing, {len(unexpected)} unexpected')

        encoder_channels = self.backbone.feature_info.channels()
        self.decoder = Decoder(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
            num_classes=num_classes,
            last_feat_size=last_feat_size,
            use_region_boundary_graph=use_region_boundary_graph,
            graph_pool_size=graph_pool_size,
            graph_init_scale=graph_init_scale,
            graph_at_mid_level=graph_at_mid_level,
            use_shallow_region_boundary_graph=use_shallow_region_boundary_graph,
            shallow_graph_pool_size=shallow_graph_pool_size,
            shallow_graph_init_scale=shallow_graph_init_scale,
            use_x0_cascade_graph=use_x0_cascade_graph,
            x0_cascade_graph_pool_size=x0_cascade_graph_pool_size,
            x0_cascade_graph_init_scale=x0_cascade_graph_init_scale,
            use_mid_bgs=use_mid_bgs,
            use_boundary_head=use_boundary_head,
            use_directional_boundary=use_directional_boundary,
            num_directions=num_directions,
            use_x0_boundary=use_x0_boundary,
            use_boundary_confidence=use_boundary_confidence,
            use_prototype_cue=use_prototype_cue,
            proto_num_classes=proto_num_classes,
            proto_momentum=proto_momentum,
            proto_min_pixels=proto_min_pixels,
            proto_warmup_steps=proto_warmup_steps,
            proto_tau=proto_tau,
            sim_mode=sim_mode,
            sim_tau=sim_tau,
            sim_per_channel_tau=sim_per_channel_tau,
            sim_alpha=sim_alpha,
            sim_sigma=sim_sigma,
            sim_metric_rank=sim_metric_rank,
            sim_edge_mlp_hidden=sim_edge_mlp_hidden,
            sim_sinkhorn_iters=sim_sinkhorn_iters,
            sim_sinkhorn_eps=sim_sinkhorn_eps,
            ndsm_fusion_mode=ndsm_fusion_mode,
            ndsm_use_raw_dsm=ndsm_use_raw_dsm,
            ndsm_use_gate=ndsm_use_gate,
            use_egss=use_egss,
            egss_elev_ch=egss_elev_ch,
            egss_use_height_gate=egss_use_height_gate,
            egss_scan_mode=egss_scan_mode,
            egss_mod_b=egss_mod_b,
            egss_mod_c=egss_mod_c,
            egss_cue_mode=egss_cue_mode,
            use_rsap=use_rsap,
            rsap_pool_mode=rsap_pool_mode,
            graph_interact_mode=graph_interact_mode,
            use_scheme_b_split=use_scheme_b_split,
            use_btc=use_btc,
            use_esdf=use_esdf,
            use_bcm=use_bcm,
            use_hwde_bypass=use_hwde_bypass,
            esdf_use_fdu=esdf_use_fdu,
            esdf_use_dar=esdf_use_dar,
            esdf_use_env=esdf_use_env,
            esdf_use_sgb=esdf_use_sgb,
            esdf_semantic_kernel=esdf_semantic_kernel,
            esdf_semantic_mode=esdf_semantic_mode,
            esdf_version=esdf_version,
            esdf_stage=esdf_stage,
            esdf_position=esdf_position,
            use_dual_stream=use_dual_stream,
            use_apem=use_apem,
        )
        self.use_egss = use_egss
        self.use_esdf = bool(use_esdf)
        self.use_btc = bool(use_btc) and not self.use_esdf
        self.btc_lambda = float(btc_lambda)
        self.btc_ignore_index = int(btc_ignore_index)
        self.esdf_lambda_c = float(esdf_lambda_c)
        self.esdf_lambda_e = float(esdf_lambda_e)
        self.esdf_lambda_d = float(esdf_lambda_d)
        self.esdf_mu_pred = float(esdf_mu_pred)
        # The prototype EMA buffer needs GT during training; training_step checks this flag.
        self.requires_target_in_train = bool(
            use_region_boundary_graph and use_boundary_confidence and use_prototype_cue
        )
        self.last_proto_loss = None
        self.last_base_logits = None
        self.last_ndsm_aux = {}
        self.last_esdf_aux = None

    def enable_esdf_only_training(self, name_filter=None):
        """Freeze the warm-started network and train only the ESDF adapter.

        name_filter restricts training to parameters whose name contains it,
        so a new branch can be screened without moving a model that already passed.
        """
        esdf = getattr(self.decoder, 'esdf_mid', None)
        if esdf is None:
            raise RuntimeError('ESDF-only training requires decoder.esdf_mid')
        self._esdf_only_training = True
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        enabled = 0
        for name, parameter in esdf.named_parameters():
            trainable = name_filter is None or name_filter in name
            parameter.requires_grad_(trainable)
            enabled += int(trainable)
        if enabled == 0:
            raise RuntimeError(f'ESDF train filter matched nothing: {name_filter!r}')
        object.__setattr__(self, '_trainable_module', esdf)
        return self

    def enable_named_training(self, name_filter, module):
        """Freeze the warm-started network and train one added module."""
        self._esdf_only_training = True
        object.__setattr__(self, '_trainable_module', module)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        enabled = 0
        for name, parameter in self.named_parameters():
            if name_filter in name:
                parameter.requires_grad_(True)
                enabled += 1
        if enabled == 0:
            raise RuntimeError(f'train filter matched nothing: {name_filter!r}')
        return self

    def train(self, mode=True):
        super().train(mode)
        if mode and getattr(self, '_esdf_only_training', False):
            # Preserve baseline BatchNorm statistics and disable its dropout.
            for module in self.modules():
                module.training = False
            self.training = True
            target = getattr(self, '_trainable_module', None)
            if target is None:
                target = self.decoder.esdf_mid
            target.train(True)
        return self

    def forward(self, x, ndsm=None, target=None):
        features = self.backbone(x)
        need_x1 = (
            (self.decoder.graph_at_mid_level and not self.decoder.use_x0_boundary)
            or (self.use_esdf and not self.decoder.use_x0_boundary)
        )
        if need_x1:
            x0, x1, x3 = features
            x0 = x0.permute(0, 3, 1, 2)
            x1 = x1.permute(0, 3, 1, 2)
            x3 = x3.permute(0, 3, 1, 2)
            out = self.decoder(x0, x3, x1=x1, target=target, ndsm=ndsm, img=x)
        else:
            x0, x3 = features
            x0 = x0.permute(0, 3, 1, 2)
            x3 = x3.permute(0, 3, 1, 2)
            out = self.decoder(x0, x3, target=target, ndsm=ndsm, img=x)

        rbcg = getattr(self.decoder, 'region_boundary_graph', None)
        self.last_proto_loss = getattr(rbcg, 'last_proto_loss', None) if rbcg is not None else None
        self.last_esdf_aux = getattr(self.decoder, 'last_esdf_aux', None)
        self.last_proto_loss = getattr(self.decoder, 'last_proto_loss', None)

        if isinstance(out, tuple):
            logits, boundary_logits = out
        else:
            logits, boundary_logits = out, None

        fusion = getattr(self.decoder, 'ndsm_fusion', None)
        if fusion is not None and ndsm is not None and fusion.mode != 'none':
            self.last_base_logits = logits.clone()
            feat = getattr(self.decoder, 'last_pre_head_feat', None)
            logits = fusion.apply_logit_fusion(logits, ndsm, feat=feat, rgb=x)
            self.last_ndsm_aux = fusion.last_aux
        else:
            self.last_base_logits = None
            self.last_ndsm_aux = {}

        if boundary_logits is not None:
            return logits, boundary_logits
        return logits

    def esdf_mid_input(self, x):
        """1/8 deep region stream fed to ESDF-R (backbone -> b3 -> deep_to_mid)."""
        x3 = self.backbone(x)[-1].permute(0, 3, 1, 2)
        return self.decoder.deep_to_mid(self.decoder.b3(x3))

    def _btc_loss(self, mask):
        from geoseg.models.boundary_transition_mamba import (
            boundary_transition_consistency_loss,
            semantic_boundary,
        )
        feat = getattr(self.decoder, 'last_btc_feat', None)
        if feat is None or self.btc_lambda <= 0:
            return mask.new_zeros(())
        edge = semantic_boundary(mask, ignore_index=self.btc_ignore_index)
        return self.btc_lambda * boundary_transition_consistency_loss(feat, edge)

    def extra_loss(self, img, logits, mask=None, ndsm=None):
        """Stage-I ESDF constraints. Add to L_seg in training_step."""
        total = logits.new_zeros(())
        if self.use_btc and mask is not None:
            total = total + self._btc_loss(mask)
        if not self.use_esdf:
            return total
        pred = logits[0] if isinstance(logits, tuple) else logits
        if getattr(self.decoder, 'esdf_mid', None) is not None:
            from geoseg.models.esdf import ESDFV4A, ESDFV4B, ESDFV5, ESDFV6LowHigh
            if isinstance(self.decoder.esdf_mid, (ESDFV5, ESDFV6LowHigh)):
                # V5/V6 use a paired forward in train_supervision.py. Their losses
                # are computed there so both views receive the configured
                # segmentation objective without detaching the backbone.
                self.last_esdf_losses = {}
                return total
            if isinstance(self.decoder.esdf_mid, ESDFV4B):
                from geoseg.losses.esdf_v2_loss import esdf_v4b_loss
                return esdf_v4b_loss(
                    self, img,
                    lambda_c=self.esdf_lambda_c,
                    lambda_e=self.esdf_lambda_e,
                    lambda_d=self.esdf_lambda_d,
                )
            if isinstance(self.decoder.esdf_mid, ESDFV4A):
                from geoseg.losses.esdf_v2_loss import esdf_v4a_loss
                return esdf_v4a_loss(self, img, lambda_c=self.esdf_lambda_c)
            from geoseg.losses.esdf_v2_loss import esdf_v2_loss
            return esdf_v2_loss(
                self, img,
                lambda_c=self.esdf_lambda_c,
                lambda_e=self.esdf_lambda_e,
                lambda_d=self.esdf_lambda_d,
            )
        from geoseg.losses.esdf_loss import esdf_stage1_loss
        return esdf_stage1_loss(
            self, img, pred, mask,
            lambda_c=self.esdf_lambda_c,
            lambda_e=self.esdf_lambda_e,
            lambda_d=self.esdf_lambda_d,
            mu_pred=self.esdf_mu_pred,
            ndsm=ndsm,
        )


class PyramidMambaDecoderHGB(PyramidMamba):
    def __init__(self,
                 backbone_name='swin_base_patch4_window12_384.ms_in22k_ft_in1k',
                 pretrained=True,
                 num_classes=6,
                 decoder_channels=128,
                 last_feat_size=32,
                 img_size=1024,
                 hgb_k=30,
                 hgb_pool_size=32,
                 hgb_init_scale=1e-3
                 ):
        super().__init__(
            backbone_name=backbone_name,
            pretrained=pretrained,
            num_classes=num_classes,
            decoder_channels=decoder_channels,
            last_feat_size=last_feat_size,
            img_size=img_size
        )
        encoder_channels = self.backbone.feature_info.channels()
        self.decoder = DecoderHGB(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
            num_classes=num_classes,
            last_feat_size=last_feat_size,
            hgb_k=hgb_k,
            hgb_pool_size=hgb_pool_size,
            hgb_init_scale=hgb_init_scale
        )


class PyramidMambaHGB(PyramidMamba):
    def __init__(self,
                 backbone_name='swin_base_patch4_window12_384.ms_in22k_ft_in1k',
                 pretrained=True,
                 num_classes=6,
                 decoder_channels=128,
                 last_feat_size=32,
                 img_size=1024,
                 hgb_stages=(0, 1, 2, 3),
                 hgb_k=30,
                 hgb_pool_size=None,
                 hgb_init_scale=1e-3,
                 hgb_injection='stage'
                 ):
        super().__init__(
            backbone_name=backbone_name,
            pretrained=pretrained,
            num_classes=num_classes,
            decoder_channels=decoder_channels,
            last_feat_size=last_feat_size,
            img_size=img_size
        )
        if hgb_injection == 'stage':
            self.hgb_injected_blocks = inject_hgb_to_swin_stages(
                self.backbone,
                hgb_stages=hgb_stages,
                hgb_k=hgb_k,
                hgb_pool_size=hgb_pool_size,
                hgb_init_scale=hgb_init_scale
            )
        elif hgb_injection == 'block':
            self.hgb_injected_blocks = inject_hgb_to_swin(
                self.backbone,
                hgb_stages=hgb_stages,
                hgb_k=hgb_k,
                hgb_pool_size=hgb_pool_size,
                hgb_init_scale=hgb_init_scale
            )
        else:
            raise ValueError("hgb_injection must be 'stage' or 'block'.")
