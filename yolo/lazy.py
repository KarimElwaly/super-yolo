import sys
from pathlib import Path

import hydra
import torch
from lightning import Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from yolo.config.config import Config
from yolo.tools.solver import InferenceModel, TrainModel, ValidateModel
from yolo.utils.logging_utils import setup


@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg: Config):
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    callbacks, loggers, save_path = setup(cfg)
    if cfg.task.task == "train" and not getattr(cfg, "quiet", False):
        callbacks.append(
            ModelCheckpoint(
                dirpath=Path(save_path) / "checkpoints",
                filename="best-{epoch:02d}",
                monitor="PyCOCO/AP @ .5:.95",
                mode="max",
                save_top_k=1,
                save_last=False,
                save_on_train_epoch_end=False,
            )
        )
        callbacks.append(
            ModelCheckpoint(
                dirpath=Path(save_path) / "checkpoints",
                save_top_k=1,
                monitor=None,
                save_last=True,
                save_on_train_epoch_end=False,
            )
        )
    if cfg.task.task == "train":
        patience = int(getattr(cfg.task, "early_stopping_patience", 0) or 0)
        if patience > 0:
            min_delta = float(getattr(cfg.task, "early_stopping_min_delta", 1e-4) or 0.0)
            callbacks.append(
                EarlyStopping(
                    monitor="PyCOCO/AP @ .5:.95",
                    mode="max",
                    patience=patience,
                    min_delta=min_delta,
                    verbose=True,
                )
            )

    trainer = Trainer(
        accelerator=getattr(cfg, "accelerator", "auto"),
        devices=cfg.device,
        max_epochs=getattr(cfg.task, "epoch", None),
        check_val_every_n_epoch=int(getattr(cfg.task, "val_interval", 1) or 1),
        precision="16-mixed",
        callbacks=callbacks,
        sync_batchnorm=True,
        logger=loggers,
        log_every_n_steps=int(getattr(cfg.task, "log_every_n_steps", 50) if getattr(cfg.task, "task", "") == "train" else 1),
        gradient_clip_val=10,
        gradient_clip_algorithm="norm",
        deterministic=True,
        enable_progress_bar=not getattr(cfg, "quiet", False),
        default_root_dir=save_path,
    )

    if cfg.task.task == "train":
        model = TrainModel(cfg)
        trainer.fit(model)
    if cfg.task.task == "validation":
        model = ValidateModel(cfg)
        trainer.validate(model)
    if cfg.task.task == "inference":
        model = InferenceModel(cfg)
        trainer.predict(model)


if __name__ == "__main__":
    main()
