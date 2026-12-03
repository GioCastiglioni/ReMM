"""Geometry metrics and diagnostic probes at chosen points of training (see geometry_metrics.py).

Epoch 0 is the initialization (measured at train start); epoch k is the end of the k-th epoch.
Every point embeds the same fixed subsets of pairs: the test pairs and the training pairs for the
diagnostic probes come from a fixed permutation, and the augmented views from a seeded loader
generator, so trajectories are comparable across epochs and configurations without touching the
training RNG. Rows go to `<out_dir>/geometry.jsonl` and to the logger under `geometry/`.
"""
import json
import os

import torch
from pytorch_lightning.callbacks import Callback
from torch.utils.data import DataLoader, Subset

from evaluation.geometry_metrics import measure


class GeometryCallback(Callback):
    def __init__(self, probe_data_module, view_data_module, epochs, out_dir,
                 n_test=2048, n_train=4096, batch_size=128, num_workers=4):
        self.epochs = {int(e) for e in epochs}
        self.out_path = os.path.join(out_dir, "geometry.jsonl")
        self.n_test, self.n_train = n_test, n_train
        self.batch_size, self.num_workers = batch_size, num_workers
        probe_data_module.setup("fit")
        view_data_module.setup("fit")
        self.sets = {"train": self._subset(probe_data_module.train_dataset, n_train),
                     "test": self._subset(probe_data_module.val_dataset, n_test),
                     "views": self._subset(view_data_module.val_dataset, n_test)}

    @staticmethod
    def _subset(dataset, n):
        idx = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:n]
        return Subset(dataset, idx.tolist())

    def _loader(self, name):
        return DataLoader(self.sets[name], batch_size=self.batch_size, shuffle=False,
                          num_workers=self.num_workers, generator=torch.Generator().manual_seed(0))

    def _run(self, trainer, pl_module, epoch):
        was_training = pl_module.training
        pl_module.eval()
        # the probes initialise their weights from the global RNG: keep training's stream untouched
        devices = [pl_module.device] if pl_module.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            rows = measure(pl_module, self._loader("train"), self._loader("test"), self._loader("views"),
                           pl_module.device)
        pl_module.train(was_training)
        for logger in trainer.loggers:
            logger.log_metrics({**{f"geometry/{k}": v for k, v in rows.items()}, "geometry/epoch": epoch},
                               step=trainer.global_step)
        with open(self.out_path, "a") as f:
            f.write(json.dumps({"epoch": epoch, "step": trainer.global_step, **rows}) + "\n")

    def on_train_start(self, trainer, pl_module):
        if 0 in self.epochs and trainer.current_epoch == 0:
            self._run(trainer, pl_module, 0)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if epoch in self.epochs:
            self._run(trainer, pl_module, epoch)
