import argparse
import os
import random
import sys
from pathlib import Path


def _patch_executable_for_ddp() -> None:
    """Make DDP respawn via gpu-python so nvidia-smi shows 'python' not conda path."""
    if os.environ.get('GEOSEG_MASK_PROCNAME', '1') == '0':
        return
    root = os.path.abspath(os.path.join(os.path.dirname(__file__)))
    wrapper = os.environ.get('GEOSEG_GPU_PYTHON', os.path.join(root, 'bin', 'gpu-python'))
    if os.path.isfile(wrapper) and os.access(wrapper, os.X_OK):
        os.environ.setdefault(
            'GPU_PYTHON_REAL',
            '/data/TeamMember/lm/sy/conda_envs/airs/bin/python',
        )
        sys.executable = wrapper


_patch_executable_for_ddp()

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch import nn

from geoseg.models.ndsm_fusion import (
    gate_sparsity_loss,
    harmful_flip_penalty,
    preservation_loss,
)
from tools.cfg import py2cfg
from tools.metric import Evaluator


def _mask_process_name(name: str = 'python') -> None:
    """Show short name in nvidia-smi/ps (incl. DDP worker processes)."""
    if os.environ.get('GEOSEG_MASK_PROCNAME', '1') == '0':
        return
    try:
        import setproctitle  # optional
        setproctitle.setproctitle(name)
        return
    except ImportError:
        pass
    try:
        import ctypes
        libc = ctypes.CDLL('libc.so.6')
        buf = ctypes.create_string_buffer(name.encode()[:15])
        libc.prctl(15, buf, 0, 0, 0)  # PR_SET_NAME
    except Exception:
        pass


_mask_process_name()


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config_path', type=Path, required=True)
    return parser.parse_args()


class EgssCheckpoint(Callback):
    """Save only trainable EGSS weights (~15KB) for Line B experiments."""

    def __init__(self, dirpath: str, filename_prefix: str):
        super().__init__()
        self.dirpath = dirpath
        self.filename_prefix = filename_prefix

    def _egss_state(self, pl_module):
        net = pl_module.net
        decoder = getattr(net, 'decoder', None)
        if decoder is None or not getattr(decoder, 'use_egss', False):
            return None
        b3 = getattr(decoder, 'b3', None)
        if b3 is None:
            return None
        mamba = getattr(b3, 'mamba', b3)
        egss = getattr(mamba, 'egss', None)
        if egss is None:
            return None
        return egss.state_dict()

    def on_train_epoch_end(self, trainer, pl_module):
        state = self._egss_state(pl_module)
        if state is None:
            return
        os.makedirs(self.dirpath, exist_ok=True)
        metrics = trainer.callback_metrics
        payload = {
            'egss': state,
            'epoch': trainer.current_epoch,
            'global_step': trainer.global_step,
            'val_F1': float(metrics['val_F1']) if 'val_F1' in metrics else None,
        }
        best_path = os.path.join(self.dirpath, f'{self.filename_prefix}-egss-best.pt')
        last_path = os.path.join(self.dirpath, f'{self.filename_prefix}-egss-last.pt')
        torch.save(payload, last_path)
        val_f1 = payload['val_F1']
        if val_f1 is None:
            return
        best_f1 = getattr(self, '_best_f1', None)
        if best_f1 is None or val_f1 >= best_f1:
            self._best_f1 = val_f1
            torch.save(payload, best_path)


class NdsmFusionCheckpoint(Callback):
    """Save only trainable nDSM fusion weights (~100KB) to survive tight disk."""

    def __init__(self, dirpath: str, filename_prefix: str):
        super().__init__()
        self.dirpath = dirpath
        self.filename_prefix = filename_prefix

    def _fusion_module(self, pl_module):
        net = pl_module.net
        decoder = getattr(net, 'decoder', None)
        return getattr(decoder, 'ndsm_fusion', None) if decoder is not None else None

    def on_train_epoch_end(self, trainer, pl_module):
        fusion = self._fusion_module(pl_module)
        if fusion is None:
            return
        os.makedirs(self.dirpath, exist_ok=True)
        metrics = trainer.callback_metrics
        payload = {
            'ndsm_fusion': fusion.state_dict(),
            'epoch': trainer.current_epoch,
            'global_step': trainer.global_step,
            'val_F1': float(metrics['val_F1']) if 'val_F1' in metrics else None,
        }
        best_path = os.path.join(self.dirpath, f'{self.filename_prefix}-ndsm-fusion-best.pt')
        last_path = os.path.join(self.dirpath, f'{self.filename_prefix}-ndsm-fusion-last.pt')
        torch.save(payload, last_path)
        val_f1 = payload['val_F1']
        if val_f1 is None:
            return
        best_f1 = getattr(self, '_best_f1', None)
        if best_f1 is None or val_f1 >= best_f1:
            self._best_f1 = val_f1
            torch.save(payload, best_path)


class Supervision_Train(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.net = config.net
        self.loss = config.loss
        self.metrics_train = Evaluator(num_class=config.num_classes)
        self.metrics_val = Evaluator(num_class=config.num_classes)
        self._apem_batch = None

    def forward(self, x, ndsm=None):
        if ndsm is not None and hasattr(self.net, 'forward'):
            try:
                return self.net(x, ndsm=ndsm)
            except TypeError:
                pass
        return self.net(x)

    def _predict(self, img, ndsm=None, target=None):
        if ndsm is not None:
            if getattr(self.net, 'requires_target_in_train', False) and self.training and target is not None:
                prediction = self.net(img, ndsm=ndsm, target=target)
            else:
                prediction = self.net(img, ndsm=ndsm)
        elif getattr(self.net, 'requires_target_in_train', False) and self.training and target is not None:
            prediction = self.net(img, target=target)
        else:
            prediction = self.net(img)

        if isinstance(prediction, tuple):
            prediction = prediction[0]
        return prediction

    def _egss_aux_loss(self, prediction, mask, img, ndsm):
        cfg = self.config
        if not getattr(cfg, 'use_egss_aux_loss', False):
            return prediction.sum() * 0.0
        if ndsm is None or not getattr(self.net, 'use_egss', False):
            return prediction.sum() * 0.0
        with torch.no_grad():
            base = self._predict(img, ndsm=None)
        w_pres = getattr(cfg, 'egss_preservation_weight', 1.0)
        return preservation_loss(prediction, base, mask) * w_pres

    def _ndsm_aux_loss(self, prediction, mask):
        cfg = self.config
        if not getattr(cfg, 'use_ndsm_aux_loss', False):
            return prediction.sum() * 0.0
        base = getattr(self.net, 'last_base_logits', None)
        if base is None:
            return prediction.sum() * 0.0
        w_pres = getattr(cfg, 'ndsm_preservation_weight', 1.0)
        w_gate = getattr(cfg, 'ndsm_gate_sparsity_weight', 0.01)
        w_harm = getattr(cfg, 'ndsm_harmful_flip_weight', 1.0)
        loss = preservation_loss(prediction, base, mask) * w_pres
        aux = getattr(self.net, 'last_ndsm_aux', {}) or {}
        if 'gate' in aux:
            loss = loss + gate_sparsity_loss(aux['gate']) * w_gate
        loss = loss + harmful_flip_penalty(base, prediction, mask) * w_harm
        return loss

    def _vf_fsf_aux_loss(self, mask):
        cfg = self.config
        if not getattr(cfg, 'use_vf_fsf_aux_loss', False):
            return mask.sum() * 0.0
        aux = getattr(self.net, 'last_vf_fsf_aux', None) or {}
        if not aux:
            return mask.sum() * 0.0
        from geoseg.models.vf_fsf import (
            vf_fsf_pfsc_loss,
            vf_fsf_sfm_penalty_loss,
            vf_fsf_band_reg,
            vf_fsf_router_entropy_loss,
        )
        ignore_index = getattr(cfg, 'ignore_index', 6)
        loss = mask.sum() * 0.0
        lam_pfsc = float(getattr(cfg, 'vf_fsf_pfsc_weight', 0.1))
        lam_m4 = float(getattr(cfg, 'vf_fsf_sfm_penalty_weight', 0.05))
        lam_band = float(getattr(cfg, 'vf_fsf_band_reg_weight', 0.01))
        lam_coarse = float(getattr(cfg, 'vf_fsf_coarse_ce_weight', 0.0))
        lam_router_entropy = float(getattr(cfg, 'vf_fsf_router_entropy_weight', 0.0))
        if lam_pfsc > 0 and 'z' in aux:
            loss = loss + lam_pfsc * vf_fsf_pfsc_loss(
                aux['z'], mask,
                margin=float(getattr(cfg, 'vf_fsf_pfsc_margin', 0.75)),
                min_pixels=int(getattr(cfg, 'vf_fsf_pfsc_min_pixels', 32)),
                erode_k=int(getattr(cfg, 'vf_fsf_pfsc_erode', 3)),
                ignore_index=ignore_index,
            )
        if lam_m4 > 0 and 'w_m' in aux and 'w_h' in aux:
            loss = loss + lam_m4 * vf_fsf_sfm_penalty_loss(
                aux['w_m'], aux['w_h'], mask,
                ignore_index=ignore_index,
                erode_k=int(getattr(cfg, 'vf_fsf_sfm_erode', 1)),
            )
        if lam_band > 0 and 'r_base' in aux:
            loss = loss + lam_band * vf_fsf_band_reg(aux['r_base'])
        if lam_coarse > 0 and 'coarse_logits' in aux:
            coarse_logits = aux['coarse_logits']
            coarse_mask = mask
            if coarse_mask.shape[-2:] != coarse_logits.shape[-2:]:
                coarse_mask = nn.functional.interpolate(
                    coarse_mask.unsqueeze(1).float(),
                    size=coarse_logits.shape[-2:],
                    mode='nearest',
                ).squeeze(1)
            loss = loss + lam_coarse * nn.functional.cross_entropy(
                coarse_logits,
                coarse_mask.long(),
                ignore_index=int(ignore_index),
            )
        if lam_router_entropy > 0 and 'router_weights' in aux:
            loss = loss + lam_router_entropy * vf_fsf_router_entropy_loss(
                aux['router_weights']
            )
        return loss

    def _set_vf_fsf_ramp(self):
        ramp_epochs = int(getattr(self.config, 'vf_fsf_ramp_epochs', 0) or 0)
        factor = 1.0 if ramp_epochs <= 0 else min(
            1.0, float(self.current_epoch + 1) / float(ramp_epochs)
        )
        decoder = getattr(self.net, 'decoder', None)
        vf_fsf = getattr(decoder, 'vf_fsf', None) if decoder is not None else None
        if vf_fsf is not None and hasattr(vf_fsf, 'set_ramp_factor'):
            vf_fsf.set_ramp_factor(factor)


    def _iabgs_aux_loss(self, mask):
        cfg = self.config
        loss = mask.sum() * 0.0
        lam_proto = float(getattr(cfg, "iabgs_proto_weight", 0.0) or 0.0)
        lam_csc = float(getattr(cfg, "iabgs_csc_weight", 0.0) or 0.0)
        if lam_proto > 0:
            pl = getattr(self.net, "last_proto_loss", None)
            if pl is not None:
                loss = loss + lam_proto * pl
        if lam_csc > 0:
            cl = getattr(self.net, "last_csc_loss", None)
            if cl is not None:
                loss = loss + lam_csc * cl
        return loss

    def training_step(self, batch, batch_idx):
        self._set_vf_fsf_ramp()
        img, mask = batch['img'], batch['gt_semantic_seg']
        if os.environ.get("USE_COPY_PASTE", "0") == "1":
            from tools.class_paste import paste_classes
            img, mask = paste_classes(img, mask)
        ndsm = batch.get('ndsm')
        use_v5_pair = bool(getattr(self.config, 'use_esdf_v5_pair', False))
        if use_v5_pair:
            ramp_epochs = int(getattr(self.config, 'v5_grl_ramp_epochs', 10))
            self.net.v5_grl_ramp = (
                1.0 if ramp_epochs <= 0
                else min(1.0, float(self.current_epoch + 1) / float(ramp_epochs))
            )
            from geoseg.losses.esdf_v5_loss import (
                esdf_v5_pair_loss,
                make_environment_intervention,
            )
            img_aug, intervention = make_environment_intervention(
                img,
                mask=mask,
                protect_car=bool(getattr(self.config, 'v6_protect_car', False)),
            )
            pair_img = torch.cat([img, img_aug], dim=0)
            pair_ndsm = torch.cat([ndsm, ndsm], dim=0) if ndsm is not None else None
            pair_target = (
                torch.cat([mask, mask], dim=0)
                if getattr(self.net, 'requires_target_in_train', False) else None
            )
            pair_prediction = self._predict(
                pair_img, ndsm=pair_ndsm, target=pair_target
            )
            prediction, prediction_aug = pair_prediction.chunk(2, dim=0)
            augmented_seg = self.loss(prediction_aug, mask)
            loss = float(
                getattr(self.config, 'v5_original_seg_weight', 0.5)
            ) * self.loss(prediction, mask)
            loss = loss + float(
                getattr(self.config, 'v5_aug_seg_weight', 0.5)
            ) * augmented_seg
            loss = loss + esdf_v5_pair_loss(
                self.net,
                prediction,
                prediction_aug,
                mask,
                intervention,
                self.config,
            )
            self.net.last_esdf_losses['v5_aug_seg'] = float(augmented_seg.detach())
        else:
            target = mask if getattr(self.net, 'requires_target_in_train', False) else None
            prediction = self._predict(img, ndsm=ndsm, target=target)
            loss = self.loss(prediction, mask)
        decoder = getattr(self.net, 'decoder', None)
        if getattr(decoder, 'apem', None) is not None:
            # The first B entries are the original views. Commit memory only after
            # backward so both views use the exact same historical prototypes.
            clean = decoder.last_pre_head_feat[:img.shape[0]].detach()
            self._apem_batch = (clean, mask)
        loss = loss + self._ndsm_aux_loss(prediction, mask)
        loss = loss + self._egss_aux_loss(prediction, mask, img, ndsm)
        loss = loss + self._vf_fsf_aux_loss(mask)
        loss = loss + self._iabgs_aux_loss(mask)
        if hasattr(self.net, 'extra_loss') and not use_v5_pair:
            loss = loss + self.net.extra_loss(img, prediction, mask, ndsm=ndsm)
        esdf_stats = getattr(self.net, 'last_esdf_losses', None)
        if esdf_stats:
            self.log_dict({f'esdf_{k}': v for k, v in esdf_stats.items()},
                          on_step=False, on_epoch=True)

        pre_mask = nn.Softmax(dim=1)(prediction).argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_train.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())
        return {'loss': loss}

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self._apem_batch is not None and os.environ.get("APEM_FREEZE", "0") != "1":
            self.net.decoder.apem.update(*self._apem_batch)
        self._apem_batch = None

    def on_train_epoch_end(self):
        mIoU = np.nanmean(self.metrics_train.Intersection_over_Union()[:-1])
        F1 = np.nanmean(self.metrics_train.F1()[:-1])
        OA = self.metrics_train.OA()
        print('train:', {'mIoU': mIoU, 'F1': F1, 'OA': OA})
        self.metrics_train.reset()
        self.log_dict({'train_mIoU': mIoU, 'train_F1': F1, 'train_OA': OA}, prog_bar=True)
        apem = getattr(getattr(self.net, 'decoder', None), 'apem', None)
        if apem is not None:
            print('APEM:', {'scale': apem.scale.detach().tanh().item(),
                            'updates': apem.updates.tolist()})

    def validation_step(self, batch, batch_idx):
        img, mask = batch['img'], batch['gt_semantic_seg']
        ndsm = batch.get('ndsm')
        prediction = self.forward(img, ndsm=ndsm)
        if isinstance(prediction, tuple):
            prediction = prediction[0]
        pre_mask = nn.Softmax(dim=1)(prediction).argmax(dim=1)
        for i in range(mask.shape[0]):
            self.metrics_val.add_batch(mask[i].cpu().numpy(), pre_mask[i].cpu().numpy())
        return {'loss_val': self.loss(prediction, mask)}

    def on_validation_epoch_end(self):
        mIoU = np.nanmean(self.metrics_val.Intersection_over_Union()[:-1])
        F1 = np.nanmean(self.metrics_val.F1()[:-1])
        OA = self.metrics_val.OA()
        print('val:', {'mIoU': mIoU, 'F1': F1, 'OA': OA})
        self.metrics_val.reset()
        self.log_dict({'val_mIoU': mIoU, 'val_F1': F1, 'val_OA': OA}, prog_bar=True)

    def configure_optimizers(self):
        return [self.config.optimizer], [self.config.lr_scheduler]

    def train_dataloader(self):
        return self.config.train_loader

    def val_dataloader(self):
        return self.config.val_loader


def main():
    args = get_args()
    seed = int(os.environ.get('SEED', '42'))
    if os.environ.get('SEED_MODEL_INIT') == '1':
        seed_everything(seed)
    config = py2cfg(args.config_path)
    seed_everything(seed)

    checkpoint_callback = ModelCheckpoint(
        save_top_k=config.save_top_k,
        monitor=config.monitor,
        save_last=getattr(config, 'save_last', True),
        save_weights_only=getattr(config, 'save_weights_only', False),
        mode=config.monitor_mode,
        dirpath=config.weights_path,
        filename=config.weights_name,
    )
    callbacks = [checkpoint_callback]
    if getattr(config, 'ndsm_fusion_only_ckpt', False):
        callbacks.append(NdsmFusionCheckpoint(config.weights_path, config.weights_name))
    if getattr(config, 'egss_only_ckpt', False):
        callbacks.append(EgssCheckpoint(config.weights_path, config.weights_name))
    logger = CSVLogger('lightning_logs', name=config.log_name)
    model = Supervision_Train(config)
    if config.pretrained_ckpt_path:
        use_egss = getattr(config, 'USE_EGSS', False) or getattr(config, 'use_egss', False)
        use_geo_dspp = getattr(config, 'USE_GEO_DSPP', False) or getattr(config, 'use_geo_dspp', False)
        if use_egss in (True, 'True'):
            from tools.load_egss_pretrained import load_egss_from_baseline
            info = load_egss_from_baseline(model, config.pretrained_ckpt_path)
            print(f'EGSS warm-start from {config.pretrained_ckpt_path}: '
                  f'missing={len(info["missing"])}, unexpected={len(info["unexpected"])}')
        elif use_geo_dspp in (True, 'True'):
            from tools.load_geo_dspp_pretrained import load_geo_dspp_from_baseline, summarize_missing
            info = load_geo_dspp_from_baseline(model, config.pretrained_ckpt_path)
            sm = summarize_missing(info['missing'])
            print(f'Geo-DSPP warm-start from {config.pretrained_ckpt_path}: '
                  f'missing={sm}, unexpected={len(info["unexpected"])}')
        else:
            from tools.warm_start import warm_start_from_ckpt
            warm_start_from_ckpt(model.net, config.pretrained_ckpt_path)

    gpus = int(getattr(config, 'gpus', 1) or 1)
    use_egss = getattr(config, 'USE_EGSS', False) or getattr(config, 'use_egss', False)
    use_geo_dspp = getattr(config, 'USE_GEO_DSPP', False) or getattr(config, 'use_geo_dspp', False)
    use_vf_fsf = getattr(config, 'USE_VF_FSF', False) or getattr(config, 'use_vf_fsf', False)
    need_find_unused = (use_egss in (True, 'True') or use_geo_dspp in (True, 'True') or use_vf_fsf in (True, 'True'))
    strategy = 'ddp_find_unused_parameters_true' if gpus > 1 else 'auto'

    trainer = pl.Trainer(
        devices=config.gpus,
        max_epochs=config.max_epoch,
        accelerator='auto',
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        callbacks=callbacks,
        strategy=strategy,
        logger=logger,
        accumulate_grad_batches=int(getattr(config, 'accumulate_grad_batches', 1) or 1),
    )
    trainer.fit(model=model, ckpt_path=config.resume_ckpt_path)


if __name__ == '__main__':
    main()
