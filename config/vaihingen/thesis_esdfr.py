# ESDF-V2 on the reproduced Vaihingen mid-BGS baseline (D4 mIoU 83.56).
# The second x0 graph, BCM and legacy deep ESDF are deliberately disabled.
# Start every formal run from vaihingen-midonly-ohem-split01-e90.ckpt.
#
# S0..S5 follow config/potsdam/thesis_esdfr.py. Defaults are the S1 adapter-only run.
import os

import albumentations as albu
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from geoseg.datasets.vaihingen_dataset import CLASSES, VaihingenDataset, val_aug
from geoseg.datasets.transform import Compose, RandomScale, SmartCropV1
from geoseg.losses import DiceLoss, JointLoss, OhemSoftCrossEntropyLoss
from geoseg.models.PyramidMamba import PyramidMamba
from tools.load_swin_pretrained import load_swin_pretrained
from tools.utils import Lookahead, process_model_params


def _env_flag(name, default):
    return os.environ.get(name, default) == "1"


max_epoch = int(os.environ.get("MAX_EPOCH", "30"))
ignore_index = len(CLASSES)
train_batch_size = int(os.environ.get("TRAIN_BS", "4"))
val_batch_size = int(os.environ.get("VAL_BS", "4"))
accumulate_grad_batches = int(os.environ.get("ACCUM", "1"))
lr = float(os.environ.get("BASE_LR", "1e-5"))
weight_decay = 0.01
backbone_lr = float(os.environ.get("BACKBONE_LR", "1e-6"))
backbone_weight_decay = 0.01
num_classes = len(CLASSES)
classes = CLASSES

AUG_MOSAIC_RATIO = 0.15
AUG_SCALE_LIST = [0.5, 0.75, 1.0, 1.25, 1.5]
AUG_CROP_SIZE = 768
AUG_MAX_RATIO = 0.75
AUG_ROTATE_P = 0.5

TRAIN_AREAS = [
    "top_mosaic_09cm_area1",
    "top_mosaic_09cm_area11",
    "top_mosaic_09cm_area13",
    "top_mosaic_09cm_area15",
    "top_mosaic_09cm_area17",
    "top_mosaic_09cm_area21",
    "top_mosaic_09cm_area23",
    "top_mosaic_09cm_area28",
    "top_mosaic_09cm_area3",
    "top_mosaic_09cm_area30",
    "top_mosaic_09cm_area34",
    "top_mosaic_09cm_area37",
    "top_mosaic_09cm_area5",
    "top_mosaic_09cm_area7",
]
VAL_AREAS = [
    "top_mosaic_09cm_area26",
    "top_mosaic_09cm_area32",
]

USE_ESDF = _env_flag("USE_ESDF", "1")
USE_FREQFUSION = _env_flag("USE_FREQFUSION", "0")
USE_BCM = _env_flag("USE_BCM", "0")
USE_HWDE = _env_flag("USE_HWDE", "0")
USE_DUAL_STREAM = _env_flag("USE_DUAL_STREAM", "0")
dual_sem_aux_weight = float(os.environ.get("DUAL_SEM_AUX_WEIGHT", "0.0"))
dual_v4r_env_weight = float(os.environ.get("DUAL_V4R_ENV_WEIGHT", "0.0"))
dual_v4r_dis_weight = float(os.environ.get("DUAL_V4R_DIS_WEIGHT", "0.0"))
GRAPH_INTERACT_MODE = os.environ.get("GRAPH_INTERACT_MODE", "cross")
use_esdf_v5_pair = _env_flag("USE_ESDF_V5_PAIR", "0")
v5_original_seg_weight = float(os.environ.get("V5_ORIG_SEG_WEIGHT", "0.5"))
v5_aug_seg_weight = float(os.environ.get("V5_AUG_SEG_WEIGHT", "0.5"))
v5_pred_consistency_weight = float(os.environ.get("V5_PRED_WEIGHT", "0.0"))
v5_feature_consistency_weight = float(os.environ.get("V5_FEATURE_WEIGHT", "0.0"))
v5_car_consistency_weight = float(os.environ.get("V5_CAR_WEIGHT", "1.0"))
v5_environment_weight = float(os.environ.get("V5_ENV_WEIGHT", "0.0"))
v5_semantic_adv_weight = float(os.environ.get("V5_SEM_ADV_WEIGHT", "0.0"))
v5_semantic_grl_scale = float(os.environ.get("V5_SEM_GRL", "1.0"))
v5_environment_class_adv_weight = float(os.environ.get("V5_ENV_CLASS_ADV_WEIGHT", "0.0"))
v5_environment_grl_scale = float(os.environ.get("V5_ENV_GRL", "1.0"))
v5_grl_ramp_epochs = int(os.environ.get("V5_GRL_RAMP_EPOCHS", "10"))
v5_correction_weight = float(os.environ.get("V5_CORRECTION_WEIGHT", "0.0"))
v6_protect_car = _env_flag("V6_PROTECT_CAR", "0")
v6_conf_pred_kl = _env_flag("V6_CONF_PRED_KL", "0")
v6_bcm_edge_weight = float(os.environ.get("V6_BCM_EDGE_WEIGHT", "0.0"))
iabgs_proto_weight = float(os.environ.get("IABGS_PROTO_WEIGHT", "0.0"))
USE_PROTO_CUE = _env_flag("USE_PROTO_CUE", "0")

weights_name = os.environ.get("EXP_TAG", "vaihingen-esdf-v2-s1")
weights_path = "model_weights/vaihingen/" + weights_name
test_weights_name = weights_name
log_name = "vaihingen/" + weights_name
monitor = os.environ.get("MONITOR", "val_mIoU")
monitor_mode = "max"
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = os.environ.get("PRETRAINED_CKPT_PATH") or None
gpus = 1
resume_ckpt_path = os.environ.get("RESUME_CKPT_PATH") or None

net = PyramidMamba(
    backbone_name="swin_base_patch4_window12_384.ms_in22k_ft_in1k",
    pretrained=False,
    num_classes=num_classes,
    decoder_channels=128,
    last_feat_size=32,
    img_size=1024,
    use_region_boundary_graph=True,
    graph_at_mid_level=True,
    graph_pool_size=16,
    graph_init_scale=0.001,
    use_shallow_region_boundary_graph=False,
    shallow_graph_pool_size=48,
    shallow_graph_init_scale=0.0005,
    use_x0_cascade_graph=False,
    use_mid_bgs=True,
    x0_cascade_graph_pool_size=48,
    x0_cascade_graph_init_scale=0.0005,
    use_x0_boundary=False,
    use_boundary_confidence=USE_PROTO_CUE,
    use_prototype_cue=USE_PROTO_CUE,
    sim_mode="prototype_aware" if USE_PROTO_CUE else "cosine",
    graph_interact_mode=GRAPH_INTERACT_MODE,
    use_btc=_env_flag("USE_BTC", "0"),
    btc_lambda=float(os.environ.get("BTC_LAMBDA", "0.1")),
    use_esdf=USE_ESDF,
    use_bcm=USE_BCM,
    use_hwde_bypass=USE_HWDE,
    use_dual_stream=USE_DUAL_STREAM,
    use_apem=_env_flag("USE_APEM", "0"),
    esdf_position=os.environ.get("ESDF_POSITION", "mid"),
    esdf_use_fdu=_env_flag("ESDF_USE_FDU", "0"),
    esdf_use_dar=_env_flag("ESDF_USE_DAR", "0"),
    esdf_use_env=_env_flag("ESDF_USE_ENV", "0"),
    esdf_use_sgb=_env_flag("ESDF_USE_SGB", "0"),
    esdf_semantic_kernel=int(os.environ.get("ESDF_SEMANTIC_KERNEL", "7")),
    esdf_semantic_mode=os.environ.get("ESDF_SEMANTIC_MODE", "local"),
    esdf_version=os.environ.get("ESDF_VERSION", "v2"),
    esdf_stage=os.environ.get("ESDF_STAGE", "semantic"),
    esdf_lambda_c=float(os.environ.get("ESDF_LAMBDA_C", "0.0")),
    esdf_lambda_e=float(os.environ.get("ESDF_LAMBDA_E", "0.0")),
    esdf_lambda_d=float(os.environ.get("ESDF_LAMBDA_D", "0.0")),
)
load_swin_pretrained(net.backbone)
FREEZE_BASELINE = _env_flag("FREEZE_BASELINE", "0")
if FREEZE_BASELINE:
    train_filter = os.environ.get("ESDF_TRAIN_FILTER") or None
    if train_filter and "bcm" in train_filter:
        net.enable_named_training(train_filter, net.decoder.bcm_mid)
    else:
        net.enable_esdf_only_training(train_filter)

if USE_FREQFUSION:
    from geoseg.models.freqfusion import FreqFusion
    net.decoder.freqfusion = FreqFusion(channels=128)
    if _env_flag("USE_APEM", "0"):
        for param in net.parameters():
            param.requires_grad_(False)
        for name, param in net.named_parameters():
            if "freqfusion." in name or (not _env_flag("APEM_FREEZE", "0") and ".apem." in name):
                param.requires_grad_(True)
        net._esdf_only_training = True
        net._trainable_module = net.decoder.freqfusion
    else:
        net.enable_named_training("freqfusion.", net.decoder.freqfusion)
    save_last = False

ce_loss = OhemSoftCrossEntropyLoss(
    smooth_factor=0.05, ignore_index=ignore_index, prob_thresh=0.7, min_kept_ratio=1.0 / 16.0,
)
loss = JointLoss(ce_loss, DiceLoss(smooth=0.05, ignore_index=ignore_index), 1.0, 1.0)
use_aux_loss = False


def get_training_transform():
    return albu.Compose([
        albu.RandomRotate90(p=AUG_ROTATE_P),
        albu.Normalize(),
    ])


def train_aug(img, mask):
    crop_aug = Compose([
        RandomScale(scale_list=AUG_SCALE_LIST, mode="value"),
        SmartCropV1(crop_size=AUG_CROP_SIZE, max_ratio=AUG_MAX_RATIO,
                    ignore_index=len(CLASSES), nopad=False),
    ])
    cropped = crop_aug(img, mask)
    img, mask = cropped[0], cropped[1]
    img, mask = np.array(img), np.array(mask)
    if img.shape[0] != 1024 or img.shape[1] != 1024:
        img = cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    aug = get_training_transform()(image=img.copy(), mask=mask.copy())
    return aug["image"], aug["mask"]


train_dataset = VaihingenDataset(
    data_root="data/vaihingen/train", mode="train",
    mosaic_ratio=AUG_MOSAIC_RATIO, transform=train_aug, area_filter=TRAIN_AREAS)
val_dataset = VaihingenDataset(
    data_root="data/vaihingen/train", mode="val", transform=val_aug, area_filter=VAL_AREAS)
test_dataset = VaihingenDataset(data_root="data/vaihingen/test", transform=val_aug)

train_loader = DataLoader(
    dataset=train_dataset, batch_size=train_batch_size, num_workers=4,
    pin_memory=True, shuffle=True, drop_last=True)
val_loader = DataLoader(
    dataset=val_dataset, batch_size=val_batch_size, num_workers=4,
    shuffle=False, pin_memory=True, drop_last=False)

if _env_flag("USE_RCM", "0"):
    from geoseg.models.rectangular_context import RectangularContext
    net.decoder.rcm = RectangularContext(128)
    net.enable_named_training("rcm.", net.decoder.rcm)
    save_last = False

if _env_flag("USE_HEAD_FT", "0"):
    net.enable_named_training("decoder.head.", net.decoder.head)
    save_last = False

if _env_flag("USE_LSK", "0"):
    from geoseg.models.large_selective_kernel import LargeSelectiveKernel
    net.decoder.lsk = LargeSelectiveKernel(128)
    net.enable_named_training("lsk.", net.decoder.lsk)
    save_last = False

if _env_flag("USE_CIGG", "0"):
    from geoseg.models.category_guided import CategoryGuidedGather
    net.decoder.cigg = CategoryGuidedGather(128, num_classes)
    net.enable_named_training("cigg.", net.decoder.cigg)
    save_last = False

if _env_flag("USE_FULLRES", "0"):
    from geoseg.models.fullres_decision import FullResDecision
    net.decoder.fullres = FullResDecision(128, num_classes)
    net.enable_named_training("fullres.", net.decoder.fullres)
    save_last = False

esdf_lr = float(os.environ.get("ESDF_LR", "1e-4"))
if _env_flag("USE_RCM", "0"):
    base_optimizer = torch.optim.AdamW(
        [param for param in net.decoder.rcm.parameters() if param.requires_grad],
        lr=float(os.environ.get("RCM_LR", "1e-4")),
        weight_decay=weight_decay,
    )
elif _env_flag("USE_HEAD_FT", "0"):
    base_optimizer = torch.optim.AdamW(
        [param for param in net.decoder.head.parameters() if param.requires_grad],
        lr=float(os.environ.get("HEAD_LR", "1e-4")),
        weight_decay=weight_decay,
    )
elif _env_flag("USE_LSK", "0"):
    base_optimizer = torch.optim.AdamW(
        [param for param in net.decoder.lsk.parameters() if param.requires_grad],
        lr=float(os.environ.get("LSK_LR", "1e-3")),
        weight_decay=weight_decay,
    )
elif _env_flag("USE_CIGG", "0"):
    base_optimizer = torch.optim.AdamW(
        [param for param in net.decoder.cigg.parameters() if param.requires_grad],
        lr=float(os.environ.get("CIGG_LR", "1e-3")),
        weight_decay=weight_decay,
    )
elif _env_flag("USE_FULLRES", "0"):
    base_optimizer = torch.optim.AdamW(
        [param for param in net.decoder.fullres.parameters() if param.requires_grad],
        lr=float(os.environ.get("FULLRES_LR", "1e-3")),
        weight_decay=weight_decay,
    )
elif USE_FREQFUSION and _env_flag("USE_APEM", "0"):
    base_optimizer = torch.optim.AdamW(
        [param for param in net.parameters() if param.requires_grad],
        lr=float(os.environ.get("STACK_LR", "1e-3")),
        weight_decay=weight_decay,
    )
elif os.environ.get("OPTIM_RECIPE", "finetune") == "baseline":
    # Same grouping as generated/split01_e90_midonly_ohem.py; ESDF shares the decoder LR.
    layerwise_params = {"backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}
    net_params = process_model_params(net, layerwise_params=layerwise_params)
    base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
else:
    backbone_params, esdf_params, decoder_params = [], [], []
    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(param)
        elif "decoder.esdf_mid." in name:
            esdf_params.append(param)
        else:
            decoder_params.append(param)
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": backbone_weight_decay})
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": lr, "weight_decay": weight_decay})
    if esdf_params:
        param_groups.append({"params": esdf_params, "lr": esdf_lr, "weight_decay": weight_decay})
    base_optimizer = torch.optim.AdamW(param_groups)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
