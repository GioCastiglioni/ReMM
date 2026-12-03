"""Dimensionality of the representation the linear probe reads, on Bimodal Trifeatures.

For every run of the chosen configurations (both arms, five seeds) this loads the final
checkpoint, embeds the test pairs exactly as the probe does -- same network (the teacher for
MM-DINO, the student for MM-BYOL, the encoder for ReMM), joint mask, unbiased pairs and the
probe's preprocessing -- and measures the spectrum of the centred embedding matrix:

  erank   exp(entropy of the normalised singular values), as in RankMe; up to min(N, D)
  pr      participation ratio of the covariance eigenvalues, (sum l)^2 / sum l^2
  d90     number of principal directions holding 90% of the variance
  top1    fraction of the variance on the first principal direction

The training logs' `teacher_rank` is measured on the projection head's output over a batch
of 64, so it is capped at 63 and does not describe the fusion output that is probed.

    python analysis/embedding_spectrum.py --out analysis/embedding_spectrum
    python analysis/embedding_spectrum.py --limit 2 --cells MM-BYOL\\ sym --seeds 42   # quick check
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")
SEEDS = ["42", "1234", "2026", "1", "7"]
ARMS = ["unbiased", "biased"]
# Run-directory patterns, without the timestamp prefix.
CELLS = {
    "CR": r"trifeatures_ReMM_cosine_neg-samples_1\.0_{arm}_s{seed}",
    "SIGReg": r"trifeatures_ReMM_mse_sigreg_0\.05_{arm}_s{seed}",
    "ReMM": r"trifeatures_ReMM_mse_split-sigreg-neg-samples_1\.0_{arm}_s{seed}",
    "MM-DINO": r"trifeatures_MMSD_dino_aug-default_{arm}_p256f5e99sp_s{seed}",
    "MM-DINO sym": r"trifeatures_MMSD_dino_aug-default_{arm}_p256f5e99spsym_s{seed}",
    "MM-BYOL": r"trifeatures_MMSD_byol_aug-default_{arm}_e99_s{seed}",
    "MM-BYOL sym": r"trifeatures_MMSD_byol_aug-default_{arm}_e99sym_s{seed}",
    "MM-DINO jtu": r"trifeatures_MMSD_dino_aug-default_{arm}_p256f5e99spjtu_s{seed}",
    "MM-BYOL jtu": r"trifeatures_MMSD_byol_aug-default_{arm}_e99jtu_s{seed}",
}
# Hyper-parameter ablations of the joint-student-only pairs (run_mmsd_round.sh D2, L1-L5),
# named by the tag the launcher appends to the group suffix.
JTU_ABLATIONS = (("dino", "p256f5e99sp", ("lr1e-4", "lr1e-3", "wdflat", "tt0.04", "bs256")),
                 ("byol", "e99", ("lr1e-4", "lr1e-3", "predlr10", "bs256")))
CELLS.update({f"MM-{obj.upper()} jtu {tag}":
              rf"trifeatures_MMSD_{obj}_aug-default_{{arm}}_{base}jtu-{re.escape(tag)}_s{{seed}}"
              for obj, base, tags in JTU_ABLATIONS for tag in tags})
# Teacher momentum 0.996 or 0.9 instead of 0.99 (run_mmsd_round.sh E1, E2), which moves the group suffix.
CELLS.update({f"MM-{obj.upper()} jtu ema0.{m}":
              rf"trifeatures_MMSD_{obj}_aug-default_{{arm}}_{pre}e{m}{post}jtu_s{{seed}}"
              for m in ("996", "9") for obj, pre, post in (("dino", "p256f5", "sp"), ("byol", "", ""))})


def find_run(cell, arm, seed):
    """The finished run of (cell, arm, seed) and its last checkpoint."""
    pattern = re.compile(r"^\d{8}_\d{6}_" + CELLS[cell].format(arm=arm, seed=seed) + "$")
    hits = []
    for d in glob.glob(os.path.join(RESULTS, "*")):
        if not pattern.match(os.path.basename(d)):
            continue
        summaries = glob.glob(os.path.join(d, "wandb", "run-*", "files", "wandb-summary.json"))
        # a run killed mid-write (e.g. by the disk quota) can leave the summary empty
        if not summaries or os.path.getsize(summaries[0]) == 0 \
                or not any(k.startswith("acc1_") for k in json.load(open(summaries[0]))):
            continue
        ckpts = sorted(glob.glob(os.path.join(d, "*", "*", "checkpoints", "epoch=99-*.ckpt")))
        if ckpts:
            hits.append((d, ckpts[-1]))
    if len(hits) != 1:
        raise RuntimeError(f"{cell} {arm} s{seed}: {len(hits)} finished runs with a checkpoint")
    return hits[0]


def load_model(ckpt_path, device):
    """Rebuild the model as `main_trifeatures.py` does and load its final weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ckpt["hyper_parameters"])
    model = instantiate(cfg.model.model, optim_kwargs=cfg.optim,
                        encoder={"encoders": instantiate(cfg.model.encoders),
                                 "input_adapters": instantiate(cfg.model.adapters)})
    missing, _ = model.load_state_dict(ckpt["state_dict"], strict=False)
    if missing:
        raise RuntimeError(f"missing keys in {ckpt_path}: {missing[:5]}")
    return model.to(device).eval(), cfg


def test_loader(cfg, limit=None):
    """The probe's own test loader: unbiased pairs, `Sup` preprocessing, all tasks."""
    dm = instantiate(cfg.data.data_module, model="Sup", biased=False, task="all")
    dm.setup("test")
    loader = dm.test_dataloader()
    if limit is None:
        return loader
    return [batch for _, batch in zip(range(limit), loader)]


def spectrum(z):
    z = z.double()
    z = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(z)
    p = (s / s.sum()).clamp_min(1e-12)
    lam = s ** 2
    frac = lam / lam.sum()
    return dict(erank=float(torch.exp(-(p * p.log()).sum())),
                pr=float(lam.sum() ** 2 / (lam ** 2).sum()),
                d90=int((torch.cumsum(frac, 0) < 0.9).sum()) + 1,
                top1=float(frac[0]),
                n=int(z.shape[0]), dim=int(z.shape[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "embedding_spectrum"))
    ap.add_argument("--cells", nargs="+", default=list(CELLS)[:7])
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--seeds", nargs="+", default=SEEDS)
    ap.add_argument("--limit", type=int, default=None, help="batches per run, for a quick check")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for cell in args.cells:
        for arm in args.arms:
            for seed in args.seeds:
                run, ckpt = find_run(cell, arm, seed)
                torch.manual_seed(int(seed))
                model, cfg = load_model(ckpt, device)
                z, _ = model.extract_features(test_loader(cfg, args.limit), mask_modalities=[[True, True]])
                row = dict(cell=cell, arm=arm, seed=seed, run=os.path.basename(run), **spectrum(z.cpu()))
                rows.append(row)
                print(f"{cell:12s} {arm:8s} s{seed:4s} erank {row['erank']:6.1f}  pr {row['pr']:6.1f}  "
                      f"d90 {row['d90']:4d}  top1 {row['top1']:.3f}  ({row['n']}x{row['dim']})", flush=True)
                del model
                torch.cuda.empty_cache()

    with open(os.path.join(args.out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = defaultdict(dict)
    print(f"\n{'cell':12s} {'arm':8s} {'erank':>12s} {'pr':>12s} {'d90':>10s} {'top1':>12s}")
    for cell in args.cells:
        for arm in args.arms:
            sel = [r for r in rows if r["cell"] == cell and r["arm"] == arm]
            agg = {k: (float(np.mean([r[k] for r in sel])), float(np.std([r[k] for r in sel], ddof=1)) if len(sel) > 1 else 0.0)
                   for k in ("erank", "pr", "d90", "top1")}
            summary[cell][arm] = agg
            print(f"{cell:12s} {arm:8s} " + " ".join(f"{agg[k][0]:7.1f}±{agg[k][1]:4.1f}" if k != "top1"
                                                    else f"{agg[k][0]:7.3f}±{agg[k][1]:.3f}" for k in ("erank", "pr", "d90", "top1")))
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(f"\nwritten {args.out}/runs.csv and summary.json")


if __name__ == "__main__":
    main()
