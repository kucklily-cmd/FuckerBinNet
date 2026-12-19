"""Auxiliary supervision for the baseline-preserving ESDF-V2 adapter.

The default experiment uses segmentation loss only. Enable these terms one at
a time after the structure-only run has passed the baseline gate.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _normalization_stats(ref: torch.Tensor):
    mean = ref.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = ref.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return mean, std


def _photometric_view(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a label-preserving photometric view and its [0,1] representation."""
    mean, std = _normalization_stats(img)
    x = (img * std + mean).clamp(0.0, 1.0)
    b, _, h, w = x.shape

    field = F.interpolate(
        x.new_empty(b, 1, 6, 6).uniform_(),
        size=(h, w),
        mode="bicubic",
        align_corners=False,
    )
    threshold = x.new_empty(b, 1, 1, 1).uniform_(0.55, 0.75)
    shadow = torch.sigmoid((field - threshold) / 0.05)
    strength = x.new_empty(b, 1, 1, 1).uniform_(0.15, 0.45)
    x = x * (1.0 - strength * shadow)
    x = x * x.new_empty(b, 3, 1, 1).uniform_(0.92, 1.08)
    x = x.clamp(1e-4, 1.0).pow(x.new_empty(b, 1, 1, 1).uniform_(0.85, 1.18))
    x = x.clamp(0.0, 1.0)
    return (x - mean) / std, x


def _illumination_target(img: torch.Tensor, hw) -> torch.Tensor:
    mean, std = _normalization_stats(img)
    img01 = (img * std + mean).clamp(0.0, 1.0)
    luminance = img01.amax(dim=1, keepdim=True)
    luminance = F.adaptive_avg_pool2d(luminance, hw)
    return F.avg_pool2d(
        luminance, kernel_size=5, stride=1, padding=2, count_include_pad=False
    )


def _cross_correlation(f_s: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
    """Scale-invariant cross-correlation; shrinking a branch cannot game it."""
    zs = f_s.float().flatten(2)
    ze = f_e.float().flatten(2)
    zs = (zs - zs.mean(-1, keepdim=True)) / (zs.std(-1, keepdim=True) + 1e-5)
    ze = (ze - ze.mean(-1, keepdim=True)) / (ze.std(-1, keepdim=True) + 1e-5)
    corr = torch.bmm(zs, ze.transpose(1, 2)) / zs.shape[-1]
    return corr.square().mean()


@contextmanager
def _frozen_bn_stats(*modules):
    saved = []
    for module in modules:
        for child in module.modules():
            if isinstance(child, nn.modules.batchnorm._BatchNorm):
                saved.append((child, child.momentum))
                child.momentum = 0.0
    try:
        yield
    finally:
        for child, momentum in saved:
            child.momentum = momentum


def esdf_v4a_loss(net, img: torch.Tensor, lambda_c: float = 0.1) -> torch.Tensor:
    """Stop-gradient semantic consistency between a view and its photometric twin."""
    esdf = net.decoder.esdf_mid
    aux = getattr(net.decoder, "last_esdf_aux", None)
    zero = img.new_zeros(())
    if esdf is None or not aux or "input" not in aux:
        net.last_esdf_losses = {}
        return zero
    semantic = esdf.encode(aux["input"].detach())
    image_aug, _ = _photometric_view(img)
    with _frozen_bn_stats(net.decoder.b3, net.decoder.deep_to_mid):
        with torch.no_grad():
            feature_aug = net.esdf_mid_input(image_aug)
    semantic_aug = esdf.encode(feature_aug)
    loss = (
        1.0
        - F.cosine_similarity(semantic_aug.float(), semantic.detach().float(), dim=1)
    ).mean()
    if lambda_c <= 0:
        weighted = zero
    else:
        weighted = lambda_c * loss
    net.last_esdf_losses = {
        "l_con": float(loss.detach()),
        "inject_norm": float(esdf.inject.weight.detach().float().norm()),
    }
    return weighted


def esdf_v4b_loss(
    net,
    img: torch.Tensor,
    lambda_c: float = 0.1,
    lambda_e: float = 0.1,
    lambda_d: float = 0.01,
) -> torch.Tensor:
    """Consistency, reconstruction, environment swapping, and decorrelation."""
    esdf = net.decoder.esdf_mid
    aux = getattr(net.decoder, "last_esdf_aux", None)
    zero = img.new_zeros(())
    if lambda_c <= 0 and lambda_e <= 0 and lambda_d <= 0:
        net.last_esdf_losses = {}
        return zero
    if esdf is None or not aux or "input" not in aux:
        net.last_esdf_losses = {}
        return zero
    feature = aux["input"].detach()
    semantic = esdf.encode_semantic(feature)
    environment = esdf.encode_environment(feature)
    image_aug, _ = _photometric_view(img)
    with _frozen_bn_stats(net.decoder.b3, net.decoder.deep_to_mid):
        with torch.no_grad():
            feature_aug = net.esdf_mid_input(image_aug)
    semantic_aug = esdf.encode_semantic(feature_aug)
    environment_aug = esdf.encode_environment(feature_aug)

    consistency = (
        1.0
        - F.cosine_similarity(semantic_aug.float(), semantic.detach().float(), dim=1)
    ).mean()
    reconstruction = F.smooth_l1_loss(esdf.reconstruct(semantic, environment), feature)
    swap_to_aug = F.smooth_l1_loss(
        esdf.reconstruct(semantic.detach(), environment_aug), feature_aug
    )
    swap_to_orig = F.smooth_l1_loss(
        esdf.reconstruct(semantic_aug.detach(), environment), feature
    )
    swapped = 0.5 * (swap_to_aug + swap_to_orig)
    decorrelation = _cross_correlation(semantic, environment)
    loss = lambda_c * consistency + lambda_e * (reconstruction + swapped) + lambda_d * decorrelation
    net.last_esdf_losses = {
        "l_con": float(consistency.detach()),
        "l_rec": float(reconstruction.detach()),
        "l_swap": float(swapped.detach()),
        "l_dis": float(decorrelation.detach()),
        "inject_norm": float(esdf.semantic.inject.weight.detach().float().norm()),
    }
    return loss


def esdf_v2_loss(
    net,
    img: torch.Tensor,
    lambda_c: float = 0.0,
    lambda_e: float = 0.0,
    lambda_d: float = 0.0,
) -> torch.Tensor:
    """Compute optional ESDF-V2 losses from the main-forward cache.

    L_con keeps the routed semantic representation stable under photometric
    changes. L_env supervises only the environment proxy. L_dis is a weak
    representation-level decorrelation term. No loss directly forces alpha
    and beta apart.
    """
    decoder = net.decoder
    esdf = getattr(decoder, "esdf_mid", None)
    aux = getattr(decoder, "last_esdf_aux", None)
    zero = img.new_zeros(())
    if esdf is None or not aux:
        net.last_esdf_losses = {}
        return zero

    # Recompute representations from a detached mid-level feature. Auxiliary
    # constraints train ESDF only; they do not alter the warm-started
    # backbone, b3 Mamba or mid-BGS through this path.
    aux_train = esdf.disentangle(aux["input"].detach())
    parts = {}
    loss = zero

    if lambda_d > 0 and aux_train.get("F_e") is not None:
        parts["l_dis"] = _cross_correlation(aux_train["F_s"], aux_train["F_e"])
        loss = loss + lambda_d * parts["l_dis"]

    need_aug = lambda_c > 0 or (lambda_e > 0 and aux_train.get("illum") is not None)
    aux_aug = None
    img_aug = None
    if need_aug:
        img_aug, _ = _photometric_view(img)
        with _frozen_bn_stats(decoder.b3, decoder.deep_to_mid):
            with torch.no_grad():
                f_aug = net.esdf_mid_input(img_aug)
        aux_aug = esdf.disentangle(f_aug)

    if lambda_c > 0:
        parts["l_con"] = (
            1.0
            - F.cosine_similarity(
                aux_aug["F_s"].float(), aux_train["F_s"].detach().float(), dim=1
            )
        ).mean()
        loss = loss + lambda_c * parts["l_con"]

    if lambda_e > 0 and aux_train.get("illum") is not None:
        original = F.l1_loss(
            aux_train["illum"],
            _illumination_target(img, aux_train["illum"].shape[-2:]),
        )
        augmented = F.l1_loss(
            aux_aug["illum"],
            _illumination_target(img_aug, aux_aug["illum"].shape[-2:]),
        )
        parts["l_env"] = 0.5 * (original + augmented)
        loss = loss + lambda_e * parts["l_env"]

    if aux_train.get("alpha") is not None:
        parts["alpha_entropy"] = -(
            aux_train["alpha"].clamp_min(1e-6).log() * aux_train["alpha"]
        ).sum(1).mean()
    if aux_train.get("beta") is not None:
        parts["beta_entropy"] = -(
            aux_train["beta"].clamp_min(1e-6).log() * aux_train["beta"]
        ).sum(1).mean()
    parts["gate_strength"] = esdf.gamma
    if hasattr(esdf, "inject"):
        parts["inject_norm"] = esdf.inject.weight.float().norm()
    else:
        parts["residual_scale"] = esdf.residual_scale
        parts["semantic_proj_norm"] = esdf.semantic_proj.weight.float().norm()
    net.last_esdf_losses = {key: float(value.detach()) for key, value in parts.items()}
    return loss
