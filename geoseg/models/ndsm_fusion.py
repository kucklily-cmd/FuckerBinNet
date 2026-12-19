"""DSM/nDSM fusion modules for Tree(3) / LowVeg(2) disambiguation.

Inspired by T2VQA (CrossGating, conditional QFormer, gated fusion) but adapted
for dense semantic segmentation with strict RGB baseline preservation.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


CLASS_LOWVEG = 2
CLASS_TREE = 3


def _conv_gn(in_ch: int, out_ch: int, k: int = 3) -> nn.Sequential:
    g = 8 if out_ch % 8 == 0 else 1
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=k // 2, bias=False),
        nn.GroupNorm(g, out_ch),
        nn.GELU(),
    )


class HeightFeatureEncoder(nn.Module):
    """Encode raw/normalized height into multi-cue features."""

    def __init__(self, out_ch: int = 32, use_raw_dsm: bool = False):
        super().__init__()
        self.use_raw_dsm = use_raw_dsm
        in_ch = 1 if use_raw_dsm else 3  # h, grad, local_std
        self.stem = _conv_gn(in_ch, out_ch)
        self.body = nn.Sequential(_conv_gn(out_ch, out_ch), _conv_gn(out_ch, out_ch))

    @staticmethod
    def build_height_cues(ndsm: torch.Tensor) -> torch.Tensor:
        """ndsm: [B,1,H,W] normalized height in [0,1]."""
        h = ndsm
        kx = ndsm.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
        ky = ndsm.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3)
        gx = F.conv2d(h, kx, padding=1)
        gy = F.conv2d(h, ky, padding=1)
        grad = torch.sqrt(gx * gx + gy * gy + 1e-6)
        local_std = F.avg_pool2d(h * h, 5, stride=1, padding=2) - F.avg_pool2d(h, 5, stride=1, padding=2).pow(2)
        local_std = torch.sqrt(local_std.clamp_min(0.0) + 1e-6)
        return torch.cat([h, grad, local_std], dim=1)

    def forward(self, ndsm: torch.Tensor) -> torch.Tensor:
        if self.use_raw_dsm:
            x = ndsm
        else:
            x = self.build_height_cues(ndsm)
        return self.body(self.stem(x))


class CrossGating2D(nn.Module):
    """T2VQA CrossGatingBlock adapted to 2D feature maps."""

    def __init__(self, x_ch: int, y_ch: int, hidden: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        hidden = hidden or y_ch
        self.proj_x = nn.Conv2d(x_ch, hidden, kernel_size=1, bias=True)
        self.proj_y = nn.Conv2d(y_ch, hidden, kernel_size=1, bias=True)
        self.gate = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=1, bias=True),
        )
        self.out = nn.Conv2d(hidden, y_ch, kernel_size=1, bias=True)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, anchor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = self.proj_x(anchor)
        y = self.proj_y(target)
        g = self.gate(x)
        y = y * g
        y = self.dropout(self.out(y))
        return target + y


def veg_pair_probs(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return p_low, p_tree, veg entropy (normalized)."""
    prob = F.softmax(logits, dim=1)
    p_low = prob[:, CLASS_LOWVEG]
    p_tree = prob[:, CLASS_TREE]
    eps = 1e-6
    ent = -(p_low * (p_low + eps).log() + p_tree * (p_tree + eps).log())
    ent = ent / math.log(2.0)
    return p_low, p_tree, ent


def compute_ambiguity_mask(
    logits: torch.Tensor,
    ndsm: Optional[torch.Tensor] = None,
    veg_prob_thresh: float = 0.35,
    entropy_thresh: float = 0.45,
    height_low: float = 0.05,
    height_high: float = 0.85,
) -> torch.Tensor:
    """Pixel gate in [0,1] for Tree/LowVeg correction."""
    prob = F.softmax(logits.detach(), dim=1)
    p_low = prob[:, CLASS_LOWVEG]
    p_tree = prob[:, CLASS_TREE]
    p_veg = p_low + p_tree
    top2 = torch.topk(prob, k=2, dim=1)
    is_tree_low = (
        ((top2.indices == CLASS_LOWVEG) | (top2.indices == CLASS_TREE)).sum(dim=1) == 2
    ).float()
    margin = top2.values[:, 0] - top2.values[:, 1]
    rgb_gate = (p_veg > veg_prob_thresh).float() * (margin < 0.25).float() * is_tree_low
    if ndsm is not None:
        h = ndsm[:, 0] if ndsm.shape[1] == 1 else ndsm[:, 0]
        height_gate = torch.sigmoid(20 * (h - height_low)) * torch.sigmoid(20 * (height_high - h))
        not_build = (prob[:, 1] < 0.5).float()
        not_road = (prob[:, 0] < 0.6).float()
        return rgb_gate * height_gate * not_build * not_road
    return rgb_gate


class TreeLowVegHeightCorrector(nn.Module):
    """Antisymmetric logit correction: LowVeg += g*delta, Tree -= g*delta."""

    def __init__(
        self,
        height_ch: int = 32,
        hidden: int = 16,
        use_gate: bool = True,
        init_scale: float = 0.05,
        use_raw_dsm: bool = False,
    ):
        super().__init__()
        self.use_gate = use_gate
        self.height_enc = HeightFeatureEncoder(out_ch=height_ch, use_raw_dsm=use_raw_dsm)
        self.delta_head = nn.Conv2d(height_ch + 2, 1, kernel_size=1, bias=True)
        self.gate_head = nn.Conv2d(height_ch + 2, 1, kernel_size=1, bias=True) if use_gate else None
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        if self.gate_head is not None:
            nn.init.zeros_(self.gate_head.weight)
            nn.init.constant_(self.gate_head.bias, -4.0)
        self.alpha = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(
        self,
        logits: torch.Tensor,
        ndsm: torch.Tensor,
        external_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h_feat = self.height_enc(ndsm)
        p_low, p_tree, ent = veg_pair_probs(logits)
        cues = torch.cat([h_feat, p_low.unsqueeze(1), p_tree.unsqueeze(1)], dim=1)
        delta = self.delta_head(cues)
        if self.use_gate and external_gate is None:
            g = torch.sigmoid(self.gate_head(cues))
        elif external_gate is not None:
            g = external_gate.unsqueeze(1) if external_gate.dim() == 3 else external_gate
        else:
            g = torch.ones_like(delta)
        corr = self.alpha * g * delta
        out = logits.clone()
        out[:, CLASS_LOWVEG] = out[:, CLASS_LOWVEG] + corr.squeeze(1)
        out[:, CLASS_TREE] = out[:, CLASS_TREE] - corr.squeeze(1)
        aux = {'delta': delta, 'gate': g, 'alpha': self.alpha.detach()}
        return out, aux


class ElevCrossGateFusion(nn.Module):
    """Feature-level nDSM fusion via CrossGating at decoder 1/4 resolution."""

    def __init__(self, feat_ch: int = 128, height_ch: int = 32, init_scale: float = 1e-3):
        super().__init__()
        self.height_enc = HeightFeatureEncoder(out_ch=height_ch)
        self.cross_gate = CrossGating2D(height_ch, feat_ch, hidden=feat_ch)
        self.gamma = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, feat: torch.Tensor, ndsm: torch.Tensor, gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.height_enc(F.interpolate(ndsm, size=feat.shape[-2:], mode='bilinear', align_corners=False))
        gated = self.cross_gate(h, feat)
        if gate is not None:
            g = gate.unsqueeze(1) if gate.dim() == 3 else gate
            g = F.interpolate(g.float(), size=feat.shape[-2:], mode='nearest')
            return feat + self.gamma * g * (gated - feat)
        return feat + self.gamma * (gated - feat)


class VegDisambiguationQFormer(nn.Module):
    """Lightweight spatial QFormer: height + RGB feat tokens cross-attend."""

    def __init__(self, feat_ch: int = 128, height_ch: int = 32, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.height_enc = HeightFeatureEncoder(out_ch=height_ch)
        self.rgb_proj = nn.Conv2d(feat_ch, feat_ch, kernel_size=1, bias=False)
        self.mem_proj = nn.Conv2d(height_ch, feat_ch, kernel_size=1, bias=False)
        layer = nn.TransformerDecoderLayer(
            d_model=feat_ch, nhead=num_heads, dim_feedforward=feat_ch * 4,
            batch_first=True, norm_first=True, activation='gelu',
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.delta_head = nn.Linear(feat_ch, 1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, logits: torch.Tensor, feat: torch.Tensor, ndsm: torch.Tensor, gate: torch.Tensor):
        b, c, h, w = feat.shape
        rgb = self.rgb_proj(feat)
        mem = self.mem_proj(self.height_enc(F.interpolate(ndsm, size=(h, w), mode='bilinear', align_corners=False)))
        q = rgb.flatten(2).transpose(1, 2)
        m = mem.flatten(2).transpose(1, 2)
        out = self.decoder(tgt=q, memory=m)
        delta_map = self.delta_head(out).transpose(1, 2).view(b, 1, h, w)
        delta_up = F.interpolate(delta_map, size=logits.shape[-2:], mode='bilinear', align_corners=False)
        g = gate.unsqueeze(1) if gate.dim() == 3 else gate
        corr = g * delta_up
        logits_out = logits.clone()
        logits_out[:, CLASS_LOWVEG] = logits_out[:, CLASS_LOWVEG] + corr.squeeze(1)
        logits_out[:, CLASS_TREE] = logits_out[:, CLASS_TREE] - corr.squeeze(1)
        return logits_out, {'delta': delta_up, 'gate': g}


class FrozenDINOv2Adapter(nn.Module):
    """Optional frozen DINOv2 dense features for E5/E6."""

    def __init__(self, out_ch: int = 128, model_name: str = 'vit_small_patch14_dinov2.lvd142m'):
        super().__init__()
        self.out_ch = out_ch
        self.model_name = model_name
        self.backbone = None
        self._load_failed = False
        self.proj = nn.Conv2d(384, out_ch, kernel_size=1, bias=False)
        nn.init.zeros_(self.proj.weight)

    def _ensure_backbone(self, device):
        if self.backbone is not None or self._load_failed:
            return
        import timm
        from tools.load_dinov2_pretrained import load_dinov2_pretrained
        try:
            self.backbone = timm.create_model(self.model_name, pretrained=False, num_classes=0)
            load_dinov2_pretrained(self.backbone)
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.to(device)
        except FileNotFoundError as exc:
            self._load_failed = True
            print(f'[FrozenDINOv2Adapter] offline weights missing, skip DINO branch: {exc}')

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        self._ensure_backbone(rgb.device)
        if self.backbone is None:
            return rgb.new_zeros(rgb.shape[0], self.out_ch, rgb.shape[2], rgb.shape[3])
        din = F.interpolate(rgb, size=(518, 518), mode='bilinear', align_corners=False)
        with torch.no_grad():
            feat = self.backbone.forward_features(din)
            if isinstance(feat, dict):
                feat = feat.get('x_norm_patchtokens', feat.get('x', None))
            if feat is None:
                raise RuntimeError('DINOv2 forward_features returned unexpected structure')
            b, n, c = feat.shape
            h = w = int(n ** 0.5)
            if h * w != n:
                # timm ViT may prepend a CLS token
                feat = feat[:, 1:, :]
                n = feat.shape[1]
                h = w = int(n ** 0.5)
            if h * w != n:
                raise RuntimeError(f'DINOv2 token grid mismatch: n={n}')
            feat = feat.transpose(1, 2).reshape(b, c, h, w)
        feat = F.interpolate(feat, size=rgb.shape[-2:], mode='bilinear', align_corners=False)
        return self.proj(feat)


def _resize_for_dino(rgb: torch.Tensor) -> torch.Tensor:
    if rgb.shape[-2] == 518 and rgb.shape[-1] == 518:
        return rgb
    return F.interpolate(rgb, size=(518, 518), mode='bilinear', align_corners=False)


class LogitFusionBaselines(nn.Module):
    """Equal-parameter concat/sum baselines at logit level (Tree/LowVeg only)."""

    def __init__(self, mode: str = 'logit_sum', height_ch: int = 32):
        super().__init__()
        self.mode = mode
        self.height_enc = HeightFeatureEncoder(out_ch=height_ch)
        self.mlp = nn.Conv2d(height_ch, 2, kernel_size=1, bias=True)
        nn.init.zeros_(self.mlp.weight)
        nn.init.zeros_(self.mlp.bias)

    def forward(self, logits: torch.Tensor, ndsm: torch.Tensor, gate: torch.Tensor):
        h = self.height_enc(ndsm)
        delta = self.mlp(h)
        g = gate.unsqueeze(1) if gate.dim() == 3 else gate
        out = logits.clone()
        if self.mode == 'logit_sum':
            out[:, CLASS_LOWVEG] = out[:, CLASS_LOWVEG] + (g * delta[:, 0]).squeeze(1)
            out[:, CLASS_TREE] = out[:, CLASS_TREE] + (g * delta[:, 1]).squeeze(1)
        else:
            stacked = torch.stack([out[:, CLASS_LOWVEG], out[:, CLASS_TREE]], dim=1)
            fused = stacked + g * delta
            out[:, CLASS_LOWVEG] = fused[:, 0]
            out[:, CLASS_TREE] = fused[:, 1]
        return out, {'delta': delta, 'gate': g}


class NDSMFusionHead(nn.Module):
    """Unified head selecting fusion mode from experiment matrix."""

    MODES = (
        'none', 'logit_residual', 'logit_nogate', 'cross_gate', 'cross_gate_logit',
        'qformer', 'dino_proj', 'logit_sum', 'logit_concat', 'raw_dsm',
    )

    def __init__(
        self,
        mode: str = 'logit_residual',
        feat_ch: int = 128,
        use_raw_dsm: bool = False,
        use_gate: bool = True,
        veg_prob_thresh: float = 0.35,
        entropy_thresh: float = 0.45,
        use_dino: bool = False,
    ):
        super().__init__()
        self.mode = mode
        self.use_gate = use_gate
        self.use_raw_dsm = use_raw_dsm
        self.veg_prob_thresh = veg_prob_thresh
        self.entropy_thresh = entropy_thresh
        self.last_aux: Dict[str, torch.Tensor] = {}

        if mode in ('logit_residual', 'logit_nogate', 'cross_gate_logit', 'dino_proj', 'qformer', 'raw_dsm'):
            self.corrector = TreeLowVegHeightCorrector(
                use_gate=use_gate,
                use_raw_dsm=(use_raw_dsm or mode == 'raw_dsm'),
            )
        else:
            self.corrector = None
        if mode in ('cross_gate', 'cross_gate_logit'):
            self.feat_fusion = ElevCrossGateFusion(feat_ch=feat_ch)
        else:
            self.feat_fusion = None
        if mode == 'qformer':
            self.qformer = VegDisambiguationQFormer(feat_ch=feat_ch)
        else:
            self.qformer = None
        if mode in ('logit_sum', 'logit_concat'):
            self.baseline = LogitFusionBaselines(mode=mode)
        else:
            self.baseline = None
        self.dino = FrozenDINOv2Adapter(out_ch=feat_ch) if mode in ('dino_proj', 'qformer') or use_dino else None

    def apply_feat_fusion(self, feat: torch.Tensor, ndsm: torch.Tensor, logits: Optional[torch.Tensor] = None):
        if self.feat_fusion is None or ndsm is None:
            return feat
        if logits is None:
            h = ndsm[:, 0] if ndsm.shape[1] == 1 else ndsm[:, 0]
            gate = torch.sigmoid(20 * (h - 0.05)) * torch.sigmoid(20 * (0.85 - h))
        else:
            gate = compute_ambiguity_mask(
                logits, ndsm, self.veg_prob_thresh, self.entropy_thresh,
            )
        gate = F.interpolate(
            gate.unsqueeze(1).float(), size=feat.shape[-2:],
            mode='nearest',
        ).squeeze(1)
        return self.feat_fusion(feat, ndsm, gate=gate)

    def apply_logit_fusion(
        self,
        logits: torch.Tensor,
        ndsm: Optional[torch.Tensor],
        feat: Optional[torch.Tensor] = None,
        rgb: Optional[torch.Tensor] = None,
    ):
        self.last_aux = {}
        if ndsm is None or self.mode == 'none':
            return logits
        gate = compute_ambiguity_mask(
            logits, ndsm, self.veg_prob_thresh, self.entropy_thresh,
        )
        if self.mode == 'qformer' and self.qformer is not None and feat is not None:
            q_feat = feat
            if self.dino is not None and rgb is not None:
                q_feat = q_feat + 0.01 * self.dino(_resize_for_dino(rgb))
            out, aux = self.qformer(logits, q_feat, ndsm, gate)
            self.last_aux = aux
            return out
        if self.baseline is not None:
            out, aux = self.baseline(logits, ndsm, gate)
            self.last_aux = aux
            return out
        if self.mode == 'dino_proj' and self.dino is not None and rgb is not None and feat is not None:
            _ = self.dino(_resize_for_dino(rgb))
        if self.corrector is not None:
            out, aux = self.corrector(logits, ndsm, external_gate=gate if self.use_gate else None)
            self.last_aux = aux
            return out
        return logits


def preservation_loss(
    logits_corr: torch.Tensor,
    logits_base: torch.Tensor,
    mask: torch.Tensor,
    lowveg_id: int = CLASS_LOWVEG,
    tree_id: int = CLASS_TREE,
) -> torch.Tensor:
    """Keep non-target pixels close to RGB baseline logits."""
    keep = ~((mask == lowveg_id) | (mask == tree_id))  # [B,H,W]
    if keep.sum() == 0:
        return logits_corr.sum() * 0.0
    keep = keep.unsqueeze(1).expand_as(logits_corr)
    return F.mse_loss(logits_corr[keep], logits_base.detach()[keep])


def gate_sparsity_loss(gate: torch.Tensor, target_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if target_mask is None:
        return gate.mean()
    return (gate * (1.0 - target_mask)).mean()


def harmful_flip_penalty(
    logits_base: torch.Tensor,
    logits_corr: torch.Tensor,
    mask: torch.Tensor,
    lowveg_id: int = CLASS_LOWVEG,
    tree_id: int = CLASS_TREE,
) -> torch.Tensor:
    """Penalize corrections that flip originally correct non-veg pixels."""
    base_pred = logits_base.argmax(dim=1)
    corr_pred = logits_corr.argmax(dim=1)
    non_veg = ~((mask == lowveg_id) | (mask == tree_id))
    harmful = non_veg & (base_pred == mask) & (corr_pred != mask)
    if harmful.sum() == 0:
        return logits_corr.sum() * 0.0
    return harmful.float().mean()
