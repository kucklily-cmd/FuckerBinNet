"""Stage-I auxiliary losses for ESDF.

L_con  : semantic consistency under photometric environment perturbation
L_env  : reconstruct an illumination/contrast proxy from Environment Branch
L_dis  : reduce channel covariance between F_s and F_e

Call after the main seg loss. Consistency uses a second forward — skip it by
setting lambda_c=0 if memory is tight.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def photometric_env_augment(img: torch.Tensor) -> torch.Tensor:
    """Brightness / contrast / per-channel illumination jitter. No geometric warp."""
    b = img.shape[0]
    brightness = img.new_empty(b, 1, 1, 1).uniform_(-0.2, 0.2)
    contrast = img.new_empty(b, 1, 1, 1).uniform_(0.75, 1.25)
    color = img.new_empty(b, 3, 1, 1).uniform_(0.9, 1.1)
    return img * contrast * color + brightness


def environment_proxy_map(img: torch.Tensor, hw) -> torch.Tensor:
    """Environmental variation proxy — not illumination GT.

    M = 0.5 |I - blur(I)| + 0.5 |I - mean_5(I)|, min-max per image, at feature size.
    """
    gray = img.mean(dim=1, keepdim=True)
    blur = F.avg_pool2d(gray, kernel_size=11, stride=1, padding=5)
    local = F.avg_pool2d(gray, kernel_size=5, stride=1, padding=2)
    proxy = 0.5 * (gray - blur).abs() + 0.5 * (gray - local).abs()
    proxy = F.interpolate(proxy, size=hw, mode="bilinear", align_corners=False)
    pmax = proxy.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return proxy / pmax


def _cosine_feat_cons(z: torch.Tensor, z_aug: torch.Tensor) -> torch.Tensor:
    z = F.adaptive_avg_pool2d(z, 1).flatten(1)
    z_aug = F.adaptive_avg_pool2d(z_aug, 1).flatten(1)
    z = F.normalize(z, dim=1)
    z_aug = F.normalize(z_aug, dim=1)
    return (1.0 - (z * z_aug).sum(dim=1)).mean()


def _pred_kl(logits: torch.Tensor, logits_aug: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    log_p = F.log_softmax(logits.detach() / tau, dim=1)
    q = F.softmax(logits_aug / tau, dim=1)
    return F.kl_div(log_p, q, reduction="mean")


def decoupling_loss(f_s: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
    """||F_s F_e^T / HW||_F^2 over channels, batch-mean."""
    b, c, h, w = f_s.shape
    hw = float(h * w)
    fs = f_s.flatten(2)
    fe = f_e.flatten(2)
    cov = torch.bmm(fs, fe.transpose(1, 2)) / hw
    return (cov * cov).mean()


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_unit(img: torch.Tensor) -> torch.Tensor:
    mean = img.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = img.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return img * std + mean


def _from_unit(img01: torch.Tensor) -> torch.Tensor:
    mean = img01.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = img01.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (img01 - mean) / std


def shadow_photometric_augment(img: torch.Tensor, shadow_p: float = 0.7) -> torch.Tensor:
    """Synthetic cast shadows + global illumination change, applied in [0,1] pixel space.

    Geometry and labels are untouched, so the semantic content of both views is identical.
    """
    x = _to_unit(img).clamp(0, 1)
    b, _, h, w = x.shape
    noise = F.interpolate(x.new_empty(b, 1, 6, 6).uniform_(), size=(h, w),
                          mode="bicubic", align_corners=False)
    thresh = x.new_empty(b, 1, 1, 1).uniform_(0.55, 0.75)
    shadow = torch.sigmoid((noise - thresh) / 0.04)
    strength = x.new_empty(b, 1, 1, 1).uniform_(0.3, 0.6)
    strength = strength * (x.new_empty(b, 1, 1, 1).uniform_() < shadow_p).float()
    x = x * (1.0 - strength * shadow)

    x = x * x.new_empty(b, 3, 1, 1).uniform_(0.92, 1.08)
    x = x.clamp(1e-4, 1).pow(x.new_empty(b, 1, 1, 1).uniform_(0.8, 1.25))
    mu = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mu) * x.new_empty(b, 1, 1, 1).uniform_(0.8, 1.2) + mu
    x = x * x.new_empty(b, 1, 1, 1).uniform_(0.75, 1.25)
    return _from_unit(x.clamp(0, 1))


def illumination_target(img: torch.Tensor, hw) -> torch.Tensor:
    """Retinex-style low-frequency illumination: smoothed max(R,G,B) at feature size."""
    lum = _to_unit(img).clamp(0, 1).amax(dim=1, keepdim=True)
    lum = F.adaptive_avg_pool2d(lum, hw)
    return F.avg_pool2d(lum, kernel_size=5, stride=1, padding=2, count_include_pad=False)


def cross_correlation_loss(f_s: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
    """Mean squared channel cross-correlation of spatially standardised F_s and F_e."""
    def _z(f):
        f = f.flatten(2).float()
        return (f - f.mean(-1, keepdim=True)) / (f.std(-1, keepdim=True) + 1e-5)
    zs, ze = _z(f_s), _z(f_e)
    corr = torch.bmm(zs, ze.transpose(1, 2)) / zs.shape[-1]
    return corr.pow(2).mean()


def esdfr_loss(net, img: torch.Tensor, lambda_c: float = 0.1, lambda_e: float = 0.05,
               lambda_d: float = 0.01) -> torch.Tensor:
    """ESDF-R constraints on the 1/8 region stream.

    L_con: F_s of the shadow/illumination view matches stop-grad F_s of the original view.
    L_env: the environment branch predicts illumination on both views.
    L_dis: F_s and F_e are channel-decorrelated.
    """
    esdf = net.decoder.esdf_mid
    aux = net.decoder.last_esdf_aux
    zero = img.new_zeros(())
    terms = {"con": zero, "env": zero, "dis": zero}
    if aux is None:
        net.last_esdf_losses = terms
        return zero

    f_s = aux["F_s"]
    if lambda_c > 0 or (lambda_e > 0 and aux["illum"] is not None):
        img_aug = shadow_photometric_augment(img)
        frozen = (net.backbone, net.decoder.b3, net.decoder.deep_to_mid)
        modes = [m.training for m in frozen]
        for m in frozen:
            m.eval()
        with torch.no_grad():
            f_aug = net.esdf_mid_input(img_aug)
        for m, mode in zip(frozen, modes):
            m.train(mode)
        aux_aug = esdf.disentangle(f_aug)
    else:
        img_aug = aux_aug = None

    if lambda_c > 0:
        cos = F.cosine_similarity(aux_aug["F_s"].float(), f_s.detach().float(), dim=1)
        terms["con"] = (1.0 - cos).mean()
    if lambda_e > 0 and aux["illum"] is not None:
        hw = aux["illum"].shape[-2:]
        terms["env"] = 0.5 * (F.l1_loss(aux["illum"].float(), illumination_target(img, hw))
                              + F.l1_loss(aux_aug["illum"].float(), illumination_target(img_aug, hw)))
    if lambda_d > 0 and aux["F_e"] is not None:
        terms["dis"] = cross_correlation_loss(f_s, aux["F_e"])

    net.last_esdf_losses = {k: v.detach() for k, v in terms.items()}
    return lambda_c * terms["con"] + lambda_e * terms["env"] + lambda_d * terms["dis"]


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_unit(img: torch.Tensor) -> torch.Tensor:
    mean = img.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = img.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return img * std + mean


def _from_unit(img01: torch.Tensor) -> torch.Tensor:
    mean = img01.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = img01.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (img01 - mean) / std


def shadow_photometric_augment(img: torch.Tensor, shadow_p: float = 0.7) -> torch.Tensor:
    """Synthetic cast shadows + global illumination change, applied in [0,1] pixel space.

    Geometry and labels are untouched, so the semantic content of both views is identical.
    """
    x = _to_unit(img).clamp(0, 1)
    b, _, h, w = x.shape
    noise = F.interpolate(x.new_empty(b, 1, 6, 6).uniform_(), size=(h, w),
                          mode="bicubic", align_corners=False)
    thresh = x.new_empty(b, 1, 1, 1).uniform_(0.55, 0.75)
    shadow = torch.sigmoid((noise - thresh) / 0.04)
    strength = x.new_empty(b, 1, 1, 1).uniform_(0.3, 0.6)
    strength = strength * (x.new_empty(b, 1, 1, 1).uniform_() < shadow_p).float()
    x = x * (1.0 - strength * shadow)

    x = x * x.new_empty(b, 3, 1, 1).uniform_(0.92, 1.08)
    x = x.clamp(1e-4, 1).pow(x.new_empty(b, 1, 1, 1).uniform_(0.8, 1.25))
    mu = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mu) * x.new_empty(b, 1, 1, 1).uniform_(0.8, 1.2) + mu
    x = x * x.new_empty(b, 1, 1, 1).uniform_(0.75, 1.25)
    return _from_unit(x.clamp(0, 1))


def illumination_target(img: torch.Tensor, hw) -> torch.Tensor:
    """Retinex-style low-frequency illumination: smoothed max(R,G,B) at feature size."""
    lum = _to_unit(img).clamp(0, 1).amax(dim=1, keepdim=True)
    lum = F.adaptive_avg_pool2d(lum, hw)
    return F.avg_pool2d(lum, kernel_size=5, stride=1, padding=2, count_include_pad=False)


def cross_correlation_loss(f_s: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
    """Mean squared channel cross-correlation of spatially standardised F_s and F_e."""
    def _z(f):
        f = f.flatten(2).float()
        return (f - f.mean(-1, keepdim=True)) / (f.std(-1, keepdim=True) + 1e-5)
    zs, ze = _z(f_s), _z(f_e)
    corr = torch.bmm(zs, ze.transpose(1, 2)) / zs.shape[-1]
    return corr.pow(2).mean()


def esdfr_loss(net, img: torch.Tensor, lambda_c: float = 0.1, lambda_e: float = 0.05,
               lambda_d: float = 0.01) -> torch.Tensor:
    """ESDF-R constraints on the 1/8 region stream.

    L_con: F_s of the shadow/illumination view matches stop-grad F_s of the original view.
    L_env: the environment branch predicts illumination on both views.
    L_dis: F_s and F_e are channel-decorrelated.
    """
    esdf = net.decoder.esdf_mid
    aux = net.decoder.last_esdf_aux
    zero = img.new_zeros(())
    terms = {"con": zero, "env": zero, "dis": zero}
    if aux is None:
        net.last_esdf_losses = terms
        return zero

    f_s = aux["F_s"]
    if lambda_c > 0 or (lambda_e > 0 and aux["illum"] is not None):
        img_aug = shadow_photometric_augment(img)
        frozen = (net.backbone, net.decoder.b3, net.decoder.deep_to_mid)
        modes = [m.training for m in frozen]
        for m in frozen:
            m.eval()
        with torch.no_grad():
            f_aug = net.esdf_mid_input(img_aug)
        for m, mode in zip(frozen, modes):
            m.train(mode)
        aux_aug = esdf.disentangle(f_aug)
    else:
        img_aug = aux_aug = None

    if lambda_c > 0:
        cos = F.cosine_similarity(aux_aug["F_s"].float(), f_s.detach().float(), dim=1)
        terms["con"] = (1.0 - cos).mean()
    if lambda_e > 0 and aux["illum"] is not None:
        hw = aux["illum"].shape[-2:]
        terms["env"] = 0.5 * (F.l1_loss(aux["illum"].float(), illumination_target(img, hw))
                              + F.l1_loss(aux_aug["illum"].float(), illumination_target(img_aug, hw)))
    if lambda_d > 0 and aux["F_e"] is not None:
        terms["dis"] = cross_correlation_loss(f_s, aux["F_e"])

    net.last_esdf_losses = {k: v.detach() for k, v in terms.items()}
    return lambda_c * terms["con"] + lambda_e * terms["env"] + lambda_d * terms["dis"]


_IMNET_MEAN = (0.485, 0.456, 0.406)
_IMNET_STD = (0.229, 0.224, 0.225)


def _denorm(img: torch.Tensor) -> torch.Tensor:
    mean = img.new_tensor(_IMNET_MEAN).view(1, 3, 1, 1)
    std = img.new_tensor(_IMNET_STD).view(1, 3, 1, 1)
    return (img * std + mean).clamp(0.0, 1.0)


def _renorm(img01: torch.Tensor) -> torch.Tensor:
    mean = img01.new_tensor(_IMNET_MEAN).view(1, 3, 1, 1)
    std = img01.new_tensor(_IMNET_STD).view(1, 3, 1, 1)
    return (img01 - mean) / std


def shadow_photometric_augment(img01: torch.Tensor, shadow_p: float = 0.7) -> torch.Tensor:
    """Synthetic cast shadows (smooth random dark regions) + global illumination jitter, in [0,1]."""
    b, _, h, w = img01.shape
    noise = F.interpolate(img01.new_empty(b, 1, 6, 6).uniform_(), size=(h, w),
                          mode="bicubic", align_corners=False)
    thresh = img01.new_empty(b, 1, 1, 1).uniform_(0.55, 0.75)
    region = torch.sigmoid((noise - thresh) / 0.05)
    strength = img01.new_empty(b, 1, 1, 1).uniform_(0.3, 0.6)
    strength = strength * (img01.new_empty(b, 1, 1, 1).uniform_() < shadow_p).float()
    out = img01 * (1.0 - strength * region)

    color = img01.new_empty(b, 3, 1, 1).uniform_(0.92, 1.08)
    gamma = img01.new_empty(b, 1, 1, 1).uniform_(0.8, 1.25)
    out = (out * color).clamp(1e-4, 1.0) ** gamma
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    contrast = img01.new_empty(b, 1, 1, 1).uniform_(0.8, 1.2)
    brightness = img01.new_empty(b, 1, 1, 1).uniform_(0.75, 1.25)
    return (((out - mean) * contrast + mean) * brightness).clamp(0.0, 1.0)


def illumination_target(img01: torch.Tensor, hw) -> torch.Tensor:
    """Retinex-style illumination proxy: smoothed max(R,G,B) at feature resolution."""
    lum = img01.amax(dim=1, keepdim=True)
    lum = F.adaptive_avg_pool2d(lum, hw)
    return F.avg_pool2d(lum, kernel_size=5, stride=1, padding=2, count_include_pad=False)


def standardized_cross_correlation(f_s: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
    """Mean squared channel cross-correlation; scale-invariant, so shrinking features cannot lower it."""
    def _z(x):
        x = x.flatten(2)
        return (x - x.mean(dim=2, keepdim=True)) / (x.std(dim=2, keepdim=True) + 1e-5)

    zs, ze = _z(f_s), _z(f_e)
    corr = torch.bmm(zs, ze.transpose(1, 2)) / zs.shape[-1]
    return (corr * corr).mean()


def esdfr_loss(net, img: torch.Tensor, lambda_c: float = 0.2, lambda_e: float = 0.1,
               lambda_d: float = 0.05) -> torch.Tensor:
    """L_con + L_env + L_dis for ESDF-R; uses aux cached by the main forward.

    The perturbed view reuses the frozen path up to the 1/8 region stream (no grad),
    so invariance is learned by ESDF-R itself and the second pass is cheap.
    """
    esdf = net.decoder.esdf_mid
    aux = net.decoder.last_esdf_aux
    zero = img.new_zeros(())
    stats = {}
    if not aux or aux.get("F_s") is None:
        net.last_esdf_losses = stats
        return zero

    img01 = _denorm(img)
    hw = aux["F_s"].shape[-2:]
    loss = zero
    need_aug = lambda_c > 0 or (lambda_e > 0 and aux.get("illum") is not None)
    aux_aug = None
    if need_aug:
        img01_aug = shadow_photometric_augment(img01)
        with torch.no_grad():
            f_aug = net.esdf_mid_input(_renorm(img01_aug))
        aux_aug = esdf.disentangle(f_aug)

    if lambda_c > 0:
        cos = F.cosine_similarity(aux_aug["F_s"], aux["F_s"].detach(), dim=1)
        l_con = (1.0 - cos).mean()
        loss = loss + lambda_c * l_con
        stats["l_con"] = l_con.detach()

    if lambda_e > 0 and aux.get("illum") is not None:
        l_env = F.l1_loss(aux["illum"], illumination_target(img01, hw))
        l_env = l_env + F.l1_loss(aux_aug["illum"], illumination_target(img01_aug, hw))
        loss = loss + lambda_e * l_env
        stats["l_env"] = l_env.detach()

    if lambda_d > 0 and aux.get("F_e") is not None:
        l_dis = standardized_cross_correlation(aux["F_s"], aux["F_e"])
        loss = loss + lambda_d * l_dis
        stats["l_dis"] = l_dis.detach()

    stats["gamma"] = esdf.gamma.detach()
    net.last_esdf_losses = stats
    return loss


def _first_logits(out):
    return out[0] if isinstance(out, tuple) else out


_IMNET_MEAN = (0.485, 0.456, 0.406)
_IMNET_STD = (0.229, 0.224, 0.225)


def _norm_stats(img: torch.Tensor):
    mean = img.new_tensor(_IMNET_MEAN).view(1, 3, 1, 1)
    std = img.new_tensor(_IMNET_STD).view(1, 3, 1, 1)
    return mean, std


def _uniform(ref: torch.Tensor, shape, lo: float, hi: float) -> torch.Tensor:
    return ref.new_empty(shape).uniform_(lo, hi)


def shadow_photometric_augment(img01: torch.Tensor) -> torch.Tensor:
    """Synthetic cast shadows + global illumination change, in [0, 1] pixel space."""
    b, _, h, w = img01.shape
    field = F.interpolate(img01.new_empty(b, 1, 6, 6).uniform_(), size=(h, w),
                          mode="bicubic", align_corners=False)
    shadow = torch.sigmoid((field - _uniform(img01, (b, 1, 1, 1), 0.55, 0.75)) / 0.04)
    strength = _uniform(img01, (b, 1, 1, 1), 0.3, 0.6)
    strength = strength * (img01.new_empty(b, 1, 1, 1).uniform_() < 0.7).float()
    x = img01 * (1.0 - strength * shadow) * _uniform(img01, (b, 3, 1, 1), 0.92, 1.08)
    x = x.clamp(1e-4, 1.0) ** _uniform(img01, (b, 1, 1, 1), 0.8, 1.25)
    mu = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mu) * _uniform(img01, (b, 1, 1, 1), 0.8, 1.2) + mu
    x = x * _uniform(img01, (b, 1, 1, 1), 0.75, 1.25)
    return x.clamp(0.0, 1.0)


def illumination_target(img01: torch.Tensor, hw) -> torch.Tensor:
    """Retinex-style illumination proxy: low-pass of max(R, G, B) at feature size."""
    v = F.adaptive_avg_pool2d(img01.amax(dim=1, keepdim=True), hw)
    return F.avg_pool2d(v, kernel_size=5, stride=1, padding=2, count_include_pad=False)


def standardized_cross_corr(f_s: torch.Tensor, f_e: torch.Tensor) -> torch.Tensor:
    """Mean squared channel cross-correlation; invariant to feature scale."""
    hw = f_s.shape[-2] * f_s.shape[-1]
    zs = f_s.flatten(2)
    ze = f_e.flatten(2)
    zs = (zs - zs.mean(-1, keepdim=True)) / (zs.std(-1, keepdim=True) + 1e-5)
    ze = (ze - ze.mean(-1, keepdim=True)) / (ze.std(-1, keepdim=True) + 1e-5)
    corr = torch.bmm(zs, ze.transpose(1, 2)) / hw
    return (corr * corr).mean()


@contextmanager
def _frozen_bn_stats(*modules):
    """Keep BN running stats untouched while the perturbed view passes through."""
    saved = []
    for mod in modules:
        for m in mod.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                saved.append((m, m.momentum))
                m.momentum = 0.0
    try:
        yield
    finally:
        for m, momentum in saved:
            m.momentum = momentum


def esdfr_loss(net, img: torch.Tensor, lambda_c: float = 0.2, lambda_e: float = 0.1,
               lambda_d: float = 0.05) -> torch.Tensor:
    """ESDF-R constraints. The perturbed view only back-propagates into ESDF-R."""
    decoder = net.decoder
    aux = getattr(decoder, "last_esdf_aux", None)
    zero = img.new_zeros(())
    if not aux:
        return zero
    esdf = decoder.esdf_mid
    mean, std = _norm_stats(img)
    img01 = (img * std + mean).clamp(0.0, 1.0)
    has_env = aux.get("illum") is not None
    parts = {}
    loss = zero

    if lambda_d > 0 and aux.get("F_e") is not None:
        parts["l_dis"] = standardized_cross_corr(aux["F_s"], aux["F_e"])
        loss = loss + lambda_d * parts["l_dis"]

    l_env = None
    if lambda_e > 0 and has_env:
        l_env = F.l1_loss(aux["illum"], illumination_target(img01, aux["illum"].shape[-2:]))

    if lambda_c > 0 or l_env is not None:
        aug01 = shadow_photometric_augment(img01)
        img_aug = (aug01 - mean) / std
        with _frozen_bn_stats(decoder.b3, decoder.deep_to_mid, esdf):
            with torch.no_grad():
                f_aug = net.esdf_mid_input(img_aug)
            aux_aug = esdf.disentangle(f_aug)
        if lambda_c > 0:
            parts["l_con"] = (1.0 - F.cosine_similarity(
                aux_aug["F_s"], aux["F_s"].detach(), dim=1)).mean()
            loss = loss + lambda_c * parts["l_con"]
        if l_env is not None:
            l_env_aug = F.l1_loss(aux_aug["illum"],
                                  illumination_target(aug01, aux_aug["illum"].shape[-2:]))
            l_env = 0.5 * (l_env + l_env_aug)

    if l_env is not None:
        parts["l_env"] = l_env
        loss = loss + lambda_e * l_env

    net.last_esdf_losses = {k: float(v.detach()) for k, v in parts.items()}
    return loss


def esdf_stage1_loss(
    net,
    img: torch.Tensor,
    logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    lambda_c: float = 0.1,
    lambda_e: float = 0.05,
    lambda_d: float = 0.01,
    mu_pred: float = 1.0,
    ndsm=None,
) -> torch.Tensor:
    decoder = getattr(net, "decoder", None)
    aux = getattr(decoder, "last_esdf_aux", None) if decoder is not None else None
    if not aux or aux.get("F_s") is None:
        return logits.new_zeros(())

    f_s = aux["F_s"]
    f_e = aux["F_e"]
    env_pred = aux.get("env_pred")
    proj_s = aux.get("proj_s")
    loss = logits.new_zeros(())

    if lambda_e > 0 and env_pred is not None:
        target = environment_proxy_map(img, env_pred.shape[-2:])
        loss = loss + lambda_e * F.l1_loss(env_pred, target)

    if lambda_d > 0:
        loss = loss + lambda_d * decoupling_loss(f_s, f_e)

    if lambda_c > 0:
        img_aug = photometric_env_augment(img)
        out_aug = net(img_aug, ndsm=ndsm, target=None)
        logits_aug = _first_logits(out_aug)
        aux_aug = getattr(decoder, "last_esdf_aux", None) or {}
        proj_aug = aux_aug.get("proj_s")
        if proj_s is not None and proj_aug is not None:
            feat_cons = _cosine_feat_cons(proj_s, proj_aug)
        else:
            feat_cons = logits.new_zeros(())
        if logits_aug.shape[-2:] != logits.shape[-2:]:
            logits_aug = F.interpolate(
                logits_aug, size=logits.shape[-2:], mode="bilinear", align_corners=False
            )
        pred_cons = _pred_kl(logits, logits_aug)
        loss = loss + lambda_c * (feat_cons + mu_pred * pred_cons)

    return loss
