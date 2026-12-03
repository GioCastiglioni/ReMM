"""Geometry of the final representations on Bimodal Trifeatures, per configuration, mask and space.

For every run (both arms, five seeds) the final checkpoint is embedded and measured with
`evaluation.geometry_metrics.measure`, whose docstring defines every metric.

    python analysis/geometry.py --out analysis/geometry
    python analysis/geometry.py --cells ReMM SIGReg --arms biased --seeds 42 --limit 4   # quick check
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from evaluation.geometry_metrics import measure  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")
SEEDS = ["42", "1234", "2026", "1", "7"]
ARMS = ["unbiased", "biased"]
# Paper configurations (Table trifeatures_main) and the MSE counterparts of Table align_control.
P = r"trifeatures_ReMM_"
CELLS = {
    "CR": P + r"cosine_neg-samples_1\.0_{arm}_s{seed}",
    "CR-Cross": P + r"cosine_neg-samples-cross_1\.0_{arm}_s{seed}",
    "CR-DCL": P + r"cosine_neg-samples-dcl_1\.0_{arm}_s{seed}",
    "CR-DCL-Cross": P + r"cosine_neg-samples-dcl-cross_1\.0_{arm}_s{seed}",
    "CR_KDE": P + r"mse_neg-samples_1\.0_{arm}_s{seed}",
    "CR-Cross_KDE": P + r"mse_neg-samples-cross_1\.0_{arm}_s{seed}",
    "SIGReg": P + r"mse_sigreg_0\.05_{arm}_s{seed}",
    "VISReg": P + r"mse_visreg_9\.0_{arm}_s{seed}",
    "SIGReg-Inter": P + r"mse_sigreg-permask_0\.05_{arm}_s{seed}",
    "MM-DINO": r"trifeatures_MMSD_dino_aug-default_{arm}_p256f5e99spjtu_s{seed}",
    "MM-BYOL": r"trifeatures_MMSD_byol_aug-default_{arm}_e99jtu_s{seed}",
    "Mix": P + r"mse_mix-sigreg-neg-samples_1\.0_{arm}_s{seed}",
    "Mix-Cross": P + r"mse_mix-sigreg-neg-samples-cross_1\.0_{arm}_s{seed}",
    "ReMM": P + r"mse_split-sigreg-neg-samples_1\.0_{arm}_s{seed}",
    "ReMM-Cross": P + r"mse_split-sigreg-neg-samples-cross_1\.0_{arm}_s{seed}",
}
DEFAULT_CELLS = list(CELLS)
# Placement study: the regularizer on the joint embedding only (not in the default set).
CELLS.update({
    "SIGReg-joint": P + r"mse_sigreg-multi_0\.05_{arm}_s{seed}",
    "CR_KDE-joint": P + r"mse_neg-samples-multi_0\.333333_{arm}_s{seed}",
})


def find_run(cell, arm, seed):
    pattern = re.compile(r"^\d{8}_\d{6}_" + CELLS[cell].format(arm=arm, seed=seed) + "$")
    hits = []
    for d in glob.glob(os.path.join(RESULTS, "*")):
        if pattern.match(os.path.basename(d)):
            ckpts = sorted(glob.glob(os.path.join(d, "*", "*", "checkpoints", "epoch=99-*.ckpt")))
            if ckpts:
                hits.append((d, ckpts[-1]))
    if len(hits) != 1:
        raise RuntimeError(f"{cell} {arm} s{seed}: {len(hits)} runs with a final checkpoint")
    return hits[0]


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ckpt["hyper_parameters"])
    model = instantiate(cfg.model.model, optim_kwargs=cfg.optim,
                        encoder={"encoders": instantiate(cfg.model.encoders),
                                 "input_adapters": instantiate(cfg.model.adapters)})
    missing, _ = model.load_state_dict(ckpt["state_dict"], strict=False)
    if missing:
        raise RuntimeError(f"missing keys in {ckpt_path}: {missing[:5]}")
    return model.to(device).eval(), cfg


def loaders(cfg, arm, limit, n_train):
    probe = instantiate(cfg.data.data_module, model="Sup", biased=False, task="all", num_workers=8)
    probe.setup("fit")
    views = instantiate(cfg.data.data_module, model="ReMM", biased=(arm == "biased"), num_workers=8)
    views.setup("fit")
    cap = lambda it, n: (b for _, b in zip(range(n), it)) if n else it
    n_tr = math.ceil(n_train / probe.batch_size)
    return (cap(probe.train_dataloader(), min(n_tr, limit or n_tr)),
            cap(probe.test_dataloader(), limit), cap(views.test_dataloader(), limit))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "geometry"))
    ap.add_argument("--cells", nargs="+", default=DEFAULT_CELLS, choices=list(CELLS))
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--seeds", nargs="+", default=SEEDS)
    ap.add_argument("--limit", type=int, default=None, help="batches per pass, for a quick check")
    ap.add_argument("--n-train", type=int, default=8192, help="training pairs for the diagnostic probes")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "runs.csv")
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            done = {(r["cell"], r["arm"], r["seed"]) for r in csv.DictReader(f)}

    for cell in args.cells:
        for arm in args.arms:
            for seed in args.seeds:
                if (cell, arm, seed) in done:
                    continue
                run, ckpt = find_run(cell, arm, seed)
                torch.manual_seed(int(seed))
                model, cfg = load_model(ckpt, device)
                rows = measure(model, *loaders(cfg, arm, args.limit, args.n_train), device)
                with open(csv_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if f.tell() == 0:
                        w.writerow(["cell", "arm", "seed", "run", "metric", "value"])
                    for k, v in rows.items():
                        w.writerow([cell, arm, seed, os.path.basename(run), k, f"{v:.6g}"])
                print(f"[geometry] {cell} {arm} s{seed}: {len(rows)} metrics", flush=True)
                del model
                torch.cuda.empty_cache()

    agg = defaultdict(list)
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            agg[(r["cell"], r["arm"], r["metric"])].append(float(r["value"]))
    summary = defaultdict(lambda: defaultdict(dict))
    for (cell, arm, metric), v in agg.items():
        summary[cell][arm][metric] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)]
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
