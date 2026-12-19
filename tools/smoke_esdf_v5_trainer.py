"""One-batch Lightning smoke test for the paired training_step integration."""
import os
import sys

import pytorch_lightning as pl

sys.path.insert(0, os.getcwd())

from tools.cfg import py2cfg  # noqa: E402
from train_supervision import Supervision_Train  # noqa: E402


def main():
    os.environ.update({
        "USE_ESDF": "1",
        "USE_BCM": "0",
        "USE_BTC": "0",
        "ESDF_VERSION": "v5",
        "ESDF_STAGE": "environment",
        "ESDF_USE_FDU": "0",
        "USE_ESDF_V5_PAIR": "1",
        "V5_PRED_WEIGHT": "0.1",
        "V5_FEATURE_WEIGHT": "0.1",
        "V5_ENV_WEIGHT": "0.1",
        "V5_SEM_ADV_WEIGHT": "0.02",
        "V5_ENV_CLASS_ADV_WEIGHT": "0.01",
        "FREEZE_BASELINE": "0",
        "MAX_EPOCH": "1",
        "TRAIN_BS": "1",
        "VAL_BS": "1",
        "ACCUM": "1",
    })
    cfg = py2cfg(sys.argv[1])
    model = Supervision_Train(cfg)
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=1,
        fast_dev_run=1,
        logger=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
    )
    trainer.fit(model)
    stats = getattr(cfg.net, "last_esdf_losses", {})
    required = {"v5_pred", "v5_feat", "v5_env_param", "v5_sem_adv"}
    assert required.issubset(stats), stats
    print("stats", stats)
    print("ESDF_V5_TRAINER_SMOKE_PASS")


if __name__ == "__main__":
    main()
