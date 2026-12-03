from omegaconf import DictConfig
import hydra
from hydra.utils import instantiate
import numpy as np
import os
import torch
import torch.nn.parallel
import torch.optim
import torch.utils.data
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
import wandb
from dataset.trifeatures import BimodalTrifeatures
from evaluation.linear_probe import LinearProbingCallback
from utils import setup_results_dir, build_run_identity, WANDB_PROJECT


@hydra.main(version_base=None, config_name="train_trifeatures", config_path="./configs")
def main(cfg: DictConfig):
    """Training/test of Multi-Modal models on synthetic toy data (bimodal trifeatures) with
    controllable attributes (shape, color, texture).

    Models currently implemented are:
        - CoMM
        - ReMM [ours!]
        - CLIP
        - CrossSelf
    """

    # fix the seed for repro
    pl.seed_everything(cfg.seed, workers=True)

    # create model + save hyper-parameters
    kwargs = dict()

    if cfg.model.name in ("CoMM", "ReMM", "MMSD"):
        kwargs["encoder"] = {
            "encoders": instantiate(cfg.model.encoders),
            "input_adapters": instantiate(cfg.model.adapters)}

    if cfg.model.name == "CLIP":
        encoders = instantiate(cfg.model.encoders)
        kwargs["visual"], kwargs["language"] = encoders[0], encoders[1]
        kwargs["image_projection"] = instantiate(cfg.model.clip_image_projection)
        kwargs["text_projection"] = instantiate(cfg.model.clip_text_projection)

    if cfg.model.name == "CrossSelf":
        encoders = instantiate(cfg.model.encoders)
        kwargs["enc1"] = encoders[0]
        kwargs["enc2"] = encoders[1]
        kwargs["head1"] = instantiate(cfg.model.visual_projection)
        kwargs["head2"] = instantiate(cfg.model.visual_projection)

    model = instantiate(cfg.model.model, optim_kwargs=cfg.optim, **kwargs)
    model.save_hyperparameters(cfg)

    # Data loading code
    biased = bool(cfg.data.data_module.get("biased", True))
    data_module = instantiate(cfg.data.data_module, model=cfg.model.name)

    # Linear probing on each task from BimodalTrifeatures. Always on unbiased pairs:
    # under `biased=True` every pair is correlated, which makes the synergy label
    # constant. `task="all"` lets one feature extraction serve the four tasks.
    downstream_names = list(BimodalTrifeatures.TASKS)
    downstream_data_module = instantiate(cfg.data.data_module, model="Sup",
                                         biased=False, task="all")

    # Each task is also probed from one modality at a time: a unique attribute must
    # be readable from its own modality only, and synergy from neither alone.
    probe_masks = {"both": [True, True], "mod1": [True, False], "mod2": [False, True]}
    # `fastsearch` is left at the upstream default of False: a coarse cost sweep can
    # pick a cost that crushes the probe into predicting the majority class, which
    # reports exactly 50.0 on a balanced binary task.
    # There is no fine-tuning stage here: these accuracies are the result.
    # Curves only: `trainer.test` below re-runs every probe on the final weights and
    # `on_test_start` ignores this setting, so thinning them changes no reported number.
    probe_every_n_epochs = int(getattr(cfg, "probe_every_n_epochs", 1))

    callbacks = [LinearProbingCallback([downstream_data_module],
                                       names=[f"{t}_{m}" for t in downstream_names],
                                       val_loaders=False,
                                       mask_modalities=[mask],
                                       split_label_columns=True,
                                       every_n_epochs=probe_every_n_epochs)
                 for m, mask in probe_masks.items()]

    # Resuming: `ckpt_path` continues training from a finished run and `wandb_id`
    # keeps the curves in that run instead of opening a second one.
    resume_ckpt = getattr(cfg, "ckpt_path", None) if cfg.mode == "train" else None
    wandb_id = getattr(cfg, "wandb_id", None)
    wandb_resume = {"id": wandb_id, "resume": "allow"} if wandb_id else {}

    # `group_suffix` marks an ablation of the pipeline itself, so its runs do not
    # land in the same cell as the reference ones when the results are harvested.
    identity = build_run_identity(cfg, dataset="trifeatures", stage="pretrain",
                                  arm="biased" if biased else "unbiased",
                                  group_suffix=getattr(cfg, "group_suffix", None))
    run_name = identity.name
    results_dir = setup_results_dir(cfg, run_name)

    # Geometry trajectories (analysis of the regularizers): off unless `geometry_epochs` is set.
    geometry_epochs = getattr(cfg, "geometry_epochs", None)
    if geometry_epochs:
        from evaluation.geometry_callback import GeometryCallback
        callbacks.append(GeometryCallback(
            instantiate(cfg.data.data_module, model="Sup", biased=False, task="all"),
            instantiate(cfg.data.data_module, model=cfg.model.name),
            epochs=geometry_epochs, out_dir=results_dir))

    # Trainer + fit
    trainer = instantiate(
        cfg.trainer,
        default_root_dir=results_dir,
        logger=[
            WandbLogger(project=WANDB_PROJECT,
                        name=run_name,
                        save_dir=results_dir,
                        **wandb_resume,
                        **identity.wandb_kwargs())],
        callbacks=callbacks
    )

    if cfg.mode == "train":
        trainer.fit(model, datamodule=data_module, ckpt_path=resume_ckpt)
        # Test the final weights: nothing is selected on the eval split.
        ckpt_path = None
    else:
        ckpt_path = getattr(cfg, "ckpt_path", None)

    trainer.test(model, datamodule=data_module, ckpt_path=ckpt_path)
    wandb.finish()


if __name__ == '__main__':
    main()
