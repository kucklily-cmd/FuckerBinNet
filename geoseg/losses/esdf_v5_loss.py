"""Paired environment intervention and identifiable ESDF-V5 objectives."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _normalization_stats(ref: torch.Tensor):
    mean = ref.new_tensor(_MEAN).view(1, 3, 1, 1)
    std = ref.new_tensor(_STD).view(1, 3, 1, 1)
    return mean, std


def make_environment_intervention(
    image: torch.Tensor,
    strength_scale: float = 1.0,
    mask: torch.Tensor | None = None,
    protect_car: bool = False,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Create a pixel-aligned NIR/R/G radiometric intervention.

    Intervention types are global radiometry, local illumination, or both.
    No crop, warp, erasing, or strong blur is used, so the segmentation target
    remains exactly aligned and small vehicles are not removed.
    """
    mean, std = _normalization_stats(image)
    x = (image * std + mean).clamp(0.0, 1.0)
    b, _, h, w = x.shape
    kind = torch.randint(0, 3, (b,), device=x.device)
    use_global = (kind != 1).to(x.dtype).view(b, 1, 1, 1)
    use_shadow = (kind != 0).to(x.dtype).view(b, 1, 1, 1)

    gain_n = x.new_empty(b, 3, 1, 1).uniform_(-1.0, 1.0) * use_global
    bias_n = x.new_empty(b, 3, 1, 1).uniform_(-1.0, 1.0) * use_global
    gamma_n = x.new_empty(b, 1, 1, 1).uniform_(-1.0, 1.0) * use_global
    strength_scale = float(strength_scale)
    gain = 1.0 + (0.15 * strength_scale) * gain_n
    bias = (0.05 * strength_scale) * bias_n
    gamma = 1.0 + (0.20 * strength_scale) * gamma_n

    # A smooth field models broad cast shadow / illumination gradients. Using
    # a random low-resolution field avoids encoding category-shaped masks.
    field = F.interpolate(
        x.new_empty(b, 1, 6, 6).uniform_(0.0, 1.0),
        size=(h, w),
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0)
    field_min = field.amin(dim=(2, 3), keepdim=True)
    field_max = field.amax(dim=(2, 3), keepdim=True)
    field = (field - field_min) / (field_max - field_min + 1e-6)
    shadow_n = x.new_empty(b, 1, 1, 1).uniform_(0.33, 1.0) * use_shadow
    shadow_strength = (0.45 * strength_scale * shadow_n).clamp(max=0.65)
    effective_shadow = shadow_strength * field

    if protect_car and mask is not None:
        car_mask = (mask == 4).unsqueeze(1).to(x.dtype)
        car_halo = F.max_pool2d(car_mask, kernel_size=7, stride=1, padding=3)
        effective_shadow = effective_shadow * (1.0 - 0.70 * car_halo)
        gamma = 1.0 + (gamma - 1.0) * (1.0 - 0.50 * car_halo)

    augmented = (x * gain + bias).clamp(1e-4, 1.0)
    augmented = augmented.pow(gamma)
    augmented = augmented * (1.0 - effective_shadow)
    augmented = augmented.clamp(0.0, 1.0)

    params = torch.cat(
        [
            gain_n.flatten(1),
            bias_n.flatten(1),
            gamma_n.flatten(1),
            shadow_n.flatten(1),
        ],
        dim=1,
    )
    targets = {
        "params": params,
        "kind": kind,
        "field": effective_shadow,
    }
    return (augmented - mean) / std, targets


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def symmetric_prediction_kl(
    logits: torch.Tensor, logits_aug: torch.Tensor, mask: torch.Tensor,
    ignore_index: int, confidence_weighted: bool = False,
) -> torch.Tensor:
    log_p = F.log_softmax(logits.float(), dim=1)
    log_q = F.log_softmax(logits_aug.float(), dim=1)
    p, q = log_p.exp(), log_q.exp()
    kl_pq = (p * (log_p - log_q)).sum(dim=1)
    kl_qp = (q * (log_q - log_p)).sum(dim=1)
    valid = mask.ne(ignore_index).to(kl_pq.dtype)
    if confidence_weighted:
        conf = 0.5 * (p.detach().amax(dim=1) + q.detach().amax(dim=1))
        valid = valid * conf.clamp(0.2, 1.0)
    return _masked_mean(0.5 * (kl_pq + kl_qp), valid)


def gt_semantic_boundary(
    mask: torch.Tensor, ignore_index: int = 6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract binary ground-truth class transition edges and valid mask."""
    valid = mask.ne(ignore_index)
    m = mask.clone()
    m[~valid] = 0
    m_f = m.unsqueeze(1).float()
    max_n = F.max_pool2d(m_f, kernel_size=3, stride=1, padding=1)
    min_n = -F.max_pool2d(-m_f, kernel_size=3, stride=1, padding=1)
    valid_eroded = -F.max_pool2d(
        (-valid.unsqueeze(1).float()), kernel_size=3, stride=1, padding=1
    )
    edge = (max_n != min_n).float() * valid_eroded
    has_car = (
        F.max_pool2d((mask == 4).unsqueeze(1).float(), 3, 1, 1) > 0
    ).float()
    weight = valid_eroded * (1.0 + 1.5 * has_car)
    return edge, weight


def supervised_bcm_edge_loss(
    edge_logits_list: list[torch.Tensor],
    mask: torch.Tensor,
    ignore_index: int = 6,
) -> torch.Tensor:
    """Supervise BCM to fire on true semantic boundaries and stay quiet on shadow edges."""
    if not edge_logits_list:
        return mask.sum() * 0.0
    gt_edge, weight = gt_semantic_boundary(mask, ignore_index=ignore_index)
    if edge_logits_list[0].shape[0] == 2 * mask.shape[0]:
        gt_edge = torch.cat([gt_edge, gt_edge], dim=0)
        weight = torch.cat([weight, weight], dim=0)

    total = mask.sum() * 0.0
    for logits in edge_logits_list:
        target = F.adaptive_max_pool2d(gt_edge, logits.shape[-2:])
        w = F.adaptive_avg_pool2d(weight, logits.shape[-2:])
        pos_weight = logits.new_tensor(4.0)
        bce = F.binary_cross_entropy_with_logits(
            logits.float(), target, pos_weight=pos_weight, reduction="none"
        )
        bce = (bce * w).sum() / w.sum().clamp_min(1.0)
        prob = torch.sigmoid(logits.float()) * (w > 0).float()
        inter = (prob * target).sum(dim=(1, 2, 3))
        dice = 1.0 - (2.0 * inter + 1.0) / (
            prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0
        )
        total = total + bce + 0.5 * dice.mean()
    return total / float(len(edge_logits_list))


def semantic_feature_consistency(
    semantic: torch.Tensor, semantic_aug: torch.Tensor, mask: torch.Tensor,
    ignore_index: int, car_weight: float,
) -> torch.Tensor:
    target = F.interpolate(
        mask[:, None].float(), size=semantic.shape[-2:], mode="nearest"
    ).squeeze(1).long()
    distance = 1.0 - F.cosine_similarity(
        semantic.float(), semantic_aug.float(), dim=1
    )
    weights = target.ne(ignore_index).to(distance.dtype)
    if car_weight != 1.0:
        weights = weights * torch.where(
            target.eq(4), weights.new_tensor(car_weight), weights.new_tensor(1.0)
        )
    return _masked_mean(distance, weights)


def esdf_v5_pair_loss(
    net,
    logits: torch.Tensor,
    logits_aug: torch.Tensor,
    mask: torch.Tensor,
    intervention: Dict[str, torch.Tensor],
    config,
) -> torch.Tensor:
    """Compute only cross-view/branch losses; view segmentation is in the trainer."""
    zero = logits.sum() * 0.0
    total = zero
    stats = {}
    ignore_index = int(getattr(config, "ignore_index", 6))

    pred_weight = float(getattr(config, "v5_pred_consistency_weight", 0.0))
    if pred_weight > 0:
        value = symmetric_prediction_kl(
            logits,
            logits_aug,
            mask,
            ignore_index=ignore_index,
            confidence_weighted=bool(getattr(config, "v6_conf_pred_kl", False)),
        )
        total = total + pred_weight * value
        stats["v5_pred"] = float(value.detach())

    bcm_edge_weight = float(getattr(config, "v6_bcm_edge_weight", 0.0))
    bcm_edge_logits = getattr(getattr(net, "decoder", None), "last_bcm_edge_logits", None)
    if bcm_edge_weight > 0 and bcm_edge_logits:
        value = supervised_bcm_edge_loss(
            bcm_edge_logits, mask, ignore_index=ignore_index
        )
        total = total + bcm_edge_weight * value
        stats["v6_bcm_edge"] = float(value.detach())

    sem_aux_weight = float(getattr(config, "dual_sem_aux_weight", 0.0))
    sem_aux_logits = getattr(getattr(net, "decoder", None), "last_sem_aux_logits", None)
    if sem_aux_weight > 0 and sem_aux_logits is not None:
        pair_mask = (
            torch.cat([mask, mask], dim=0)
            if sem_aux_logits.shape[0] == 2 * mask.shape[0] else mask
        )
        sem_aux_logits = F.interpolate(
            sem_aux_logits.float(), size=pair_mask.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        value = F.cross_entropy(sem_aux_logits, pair_mask, ignore_index=ignore_index)
        total = total + sem_aux_weight * value
        stats["dual_sem_aux"] = float(value.detach())

    aux = getattr(getattr(net, "decoder", None), "last_esdf_aux", None) or {}
    semantic_all = aux.get("S")
    batch = mask.shape[0]
    semantic = semantic_aug = None
    if semantic_all is not None and semantic_all.shape[0] == 2 * batch:
        semantic, semantic_aug = semantic_all[:batch], semantic_all[batch:]

    feature_weight = float(getattr(config, "v5_feature_consistency_weight", 0.0))
    if feature_weight > 0 and semantic is not None:
        value = semantic_feature_consistency(
            semantic,
            semantic_aug,
            mask,
            ignore_index=ignore_index,
            car_weight=float(getattr(config, "v5_car_consistency_weight", 1.0)),
        )
        total = total + feature_weight * value
        stats["v5_feat"] = float(value.detach())

    esdf = getattr(getattr(net, "decoder", None), "esdf_mid", None)
    v4r_env_weight = float(getattr(config, "dual_v4r_env_weight", 0.0))
    v4r_dis_weight = float(getattr(config, "dual_v4r_dis_weight", 0.0))
    feature_all = aux.get("input")
    environment_all = aux.get("F_e")
    if (
        (v4r_env_weight > 0 or v4r_dis_weight > 0)
        and esdf is not None
        and hasattr(esdf, "reconstruct")
        and semantic is not None
        and torch.is_tensor(feature_all)
        and torch.is_tensor(environment_all)
        and feature_all.shape[0] == 2 * batch
    ):
        from geoseg.losses.esdf_v2_loss import _cross_correlation

        target = feature_all.detach()
        feat, feat_aug = target[:batch], target[batch:]
        env, env_aug = environment_all[:batch], environment_all[batch:]
        if v4r_env_weight > 0:
            rec = F.smooth_l1_loss(esdf.reconstruct(semantic_all, environment_all), target)
            swap = 0.5 * (
                F.smooth_l1_loss(esdf.reconstruct(semantic.detach(), env_aug), feat_aug)
                + F.smooth_l1_loss(esdf.reconstruct(semantic_aug.detach(), env), feat)
            )
            total = total + v4r_env_weight * (rec + swap)
            stats["dual_v4r_rec"] = float(rec.detach())
            stats["dual_v4r_swap"] = float(swap.detach())
        if v4r_dis_weight > 0:
            dis = _cross_correlation(semantic_all, environment_all)
            total = total + v4r_dis_weight * dis
            stats["dual_v4r_dis"] = float(dis.detach())

    env_global_all = aux.get("env_global")
    env_weight = float(getattr(config, "v5_environment_weight", 0.0))
    if (
        env_weight > 0
        and esdf is not None
        and env_global_all is not None
        and env_global_all.shape[0] == 2 * batch
    ):
        env, env_aug = env_global_all[:batch], env_global_all[batch:]
        params_pred, kind_pred = esdf.predict_environment_delta(env, env_aug)
        param_loss = F.smooth_l1_loss(params_pred, intervention["params"])
        type_loss = F.cross_entropy(kind_pred, intervention["kind"])
        env_field_all = aux.get("env_field")
        field_loss = zero
        smooth_loss = zero
        if env_field_all is not None:
            field, field_aug = env_field_all[:batch], env_field_all[batch:]
            target_field = F.adaptive_avg_pool2d(
                intervention["field"], field.shape[-2:]
            )
            field_loss = F.smooth_l1_loss((field_aug - field).abs(), target_field)
            # LRD-Net (2025) structure-aware illumination smoothness:
            # || grad(E) * exp(-lambda_g * |grad(S)|) ||_2^2
            if semantic_all is not None and env_field_all.shape[-2] > 1:
                sem_pool = F.adaptive_avg_pool2d(
                    semantic_all.detach().float(), env_field_all.shape[-2:]
                )
                sem_gx = (sem_pool[:, :, :, 1:] - sem_pool[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
                sem_gy = (sem_pool[:, :, 1:, :] - sem_pool[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
                env_gx = env_field_all[:, :, :, 1:].float() - env_field_all[:, :, :, :-1].float()
                env_gy = env_field_all[:, :, 1:, :].float() - env_field_all[:, :, :-1, :].float()
                wx = torch.exp(-4.0 * sem_gx)
                wy = torch.exp(-4.0 * sem_gy)
                smooth_loss = (env_gx.pow(2) * wx).mean() + (env_gy.pow(2) * wy).mean()
        value = param_loss + 0.25 * type_loss + field_loss + 0.20 * smooth_loss
        total = total + env_weight * value
        stats.update({
            "v5_env_param": float(param_loss.detach()),
            "v5_env_type": float(type_loss.detach()),
            "v5_env_field": float(field_loss.detach()),
            "v6_env_smooth": float(smooth_loss.detach()),
        })

    semantic_adv_weight = float(getattr(config, "v5_semantic_adv_weight", 0.0))
    if semantic_adv_weight > 0 and semantic is not None and esdf is not None:
        pred = esdf.predict_environment_from_semantic(
            semantic,
            semantic_aug,
            reverse_scale=(
                float(getattr(config, "v5_semantic_grl_scale", 1.0))
                * float(getattr(net, "v5_grl_ramp", 1.0))
            ),
        )
        value = F.smooth_l1_loss(pred, intervention["params"])
        total = total + semantic_adv_weight * value
        stats["v5_sem_adv"] = float(value.detach())

    class_adv_weight = float(getattr(config, "v5_environment_class_adv_weight", 0.0))
    env_local_all = aux.get("env_local")
    if (
        class_adv_weight > 0
        and esdf is not None
        and env_local_all is not None
        and env_local_all.shape[0] == 2 * batch
    ):
        class_logits = esdf.classify_environment(
            env_local_all,
            reverse_scale=(
                float(getattr(config, "v5_environment_grl_scale", 1.0))
                * float(getattr(net, "v5_grl_ramp", 1.0))
            ),
        )
        class_target = F.interpolate(
            torch.cat([mask, mask], dim=0)[:, None].float(),
            size=class_logits.shape[-2:],
            mode="nearest",
        ).squeeze(1).long()
        value = F.cross_entropy(
            class_logits, class_target, ignore_index=ignore_index
        )
        total = total + class_adv_weight * value
        stats["v5_env_class_adv"] = float(value.detach())

    correction_weight = float(getattr(config, "v5_correction_weight", 0.0))
    correction = aux.get("correction")
    if correction_weight > 0 and torch.is_tensor(correction) and correction.ndim > 0:
        value = correction.float().abs().mean()
        total = total + correction_weight * value
        stats["v5_correction"] = float(value.detach())

    stats["v5_total"] = float(total.detach())
    net.last_esdf_losses = stats
    return total
