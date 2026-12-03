"""Collect every finished run into two tables.

Reads each run's `config.yaml` for the typed `exp` block `build_run_identity` writes
and its `wandb-summary.json` for the metrics, so nothing depends on parsing a run
name. Runs from before the identity rework have no `exp.dataset`; their arm field is
used to recognise them as Trifeatures so the existing results stay readable.

  python analysis/harvest.py                 # both tables
  python analysis/harvest.py --csv rows.csv  # also the tidy one-row-per-run dump
  python analysis/harvest.py --keys <run>    # what metrics a given run actually logged
"""
import argparse, csv, glob, json, os, re, sys
from collections import defaultdict

import numpy as np
import yaml

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# The one number each dataset contributes to the common table, and how to read it.
# Trifeatures is the exception: its headline is CoMM's Avg, which needs both arms.
# The flag says whether the metric is a fraction to be shown as a percentage.
HEADLINE = {
    "mosi":             ("acc1_mosi_both",             "acc1",  True),
    "humor":            ("acc1_humor_both",            "acc1",  True),
    "sarcasm":          ("acc1_sarcasm_both",          "acc1",  True),
    # Hateful Memes is balanced-binary and reported as AUROC in the literature;
    # MM-IMDb is 23-label multilabel, reported as macro F1 (weighted F1 is logged too).
    "hateful_memes":    ("roc_auc_hateful_memes_both", "AUROC", True),
    "mmimdb":           ("f1_mean_mmimdb_both",        "F1-macro", True),
}
# Trifeatures' four components, all read from the joint mask.
TRI = {"R": "acc1_share_both", "U1": "acc1_unique1_both",
       "U2": "acc1_unique2_both", "S": "acc1_synergy_both"}
# CoMM's convention: R and U from the unbiased arm, S from the biased one.
TRI_ARM = {"R": "unbiased", "U1": "unbiased", "U2": "unbiased", "S": "biased"}


def load_runs():
    rows = []
    for summ in glob.glob(os.path.join(RESULTS, "*", "wandb", "run-*", "files",
                                       "wandb-summary.json")):
        cfg_path = os.path.join(os.path.dirname(summ), "config.yaml")
        if not os.path.exists(cfg_path):
            continue
        try:
            with open(summ) as f:
                metrics = json.load(f)
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f) or {}
        except Exception:
            continue
        exp = (cfg.get("exp") or {}).get("value") or {}
        if not exp:
            continue
        dataset = exp.get("dataset")
        arm = exp.get("arm")
        if dataset is None:
            # pre-rework run: only Trifeatures ever carried `biased`
            if "biased" in exp:
                dataset = "trifeatures"
                arm = "biased" if exp["biased"] else "unbiased"
            else:
                continue
        cell = exp.get("cell")
        # An ablation run shares its cell with the reference one; without this the
        # two collapse onto the same (cell, seed) key and which survives is glob order.
        if cell is not None and exp.get("group_suffix"):
            cell = f"{cell}@{exp['group_suffix']}"
        if cell is None:
            cell = (f"{exp.get('reconstruction')}-{exp.get('regularization')}-"
                    f"{exp.get('reg_weight')}" if exp.get("reconstruction") not in (None, "na")
                    else str(exp.get("model", "?")).lower())
        rows.append(dict(dataset=dataset, family=exp.get("family", "?"), cell=cell,
                         arm=arm, seed=exp.get("seed"),
                         run=os.path.basename(os.path.dirname(os.path.dirname(
                             os.path.dirname(os.path.dirname(summ))))),
                         metrics=metrics))
    return rows


def pct(v):
    """Probe accuracies are logged in [0,1]; mIoU and R² are already fractions."""
    return v * 100.0 if v is not None and abs(v) <= 1.0 else v


def agg(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0), len(vals)


def trifeatures_avg(rows):
    """CoMM's Avg per seed: (R + S + (U1+U2)/2) / 3, R and U unbiased, S biased."""
    by = defaultdict(dict)                       # (cell, seed) -> component -> value
    for r in rows:
        if r["dataset"] != "trifeatures":
            continue
        for comp, key in TRI.items():
            if r["arm"] == TRI_ARM[comp] and key in r["metrics"]:
                by[(r["cell"], r["seed"])][comp] = pct(r["metrics"][key])
    out = defaultdict(list)                      # cell -> [avg per seed]
    comps = defaultdict(lambda: defaultdict(list))
    for (cell, seed), c in by.items():
        for comp, v in c.items():
            comps[cell][comp].append(v)
        if len(c) == 4:
            out[cell].append((c["R"] + c["S"] + (c["U1"] + c["U2"]) / 2) / 3)
    return out, comps


def fmt(mean, sd, n, prec=1):
    if mean is None:
        return "     ·    "
    return (f"{mean:6.{prec}f}±{sd:4.{prec}f}" if n > 1
            else f"{mean:6.{prec}f}     ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--keys", help="print the metric keys of the first run of this dataset")
    a = ap.parse_args()

    rows = load_runs()
    if not rows:
        print(f"No finished runs under {RESULTS}"); return 0

    if a.keys:
        for r in rows:
            if r["dataset"] == a.keys:
                print(f"{r['run']}\n" + "\n".join(
                    f"  {k}" for k in sorted(r["metrics"]) if not k.startswith("_")))
                return 0
        print(f"no run for dataset {a.keys!r}"); return 1

    tri_avg, tri_comps = trifeatures_avg(rows)

    # ---- common table: one headline number per (cell, dataset) ----
    datasets = ["trifeatures"] + [d for d in HEADLINE if any(r["dataset"] == d for r in rows)]
    cells = sorted({r["cell"] for r in rows})
    table = defaultdict(dict)
    for cell in cells:
        m, s, n = agg(tri_avg.get(cell, []))
        table[cell]["trifeatures"] = (m, s, n)
        for ds in datasets[1:]:
            key, _, scale = HEADLINE[ds]
            vals = [(None if v is None else (pct(v) if scale is True else v * scale))
                    for v in (r["metrics"].get(key) for r in rows
                              if r["dataset"] == ds and r["cell"] == cell)]
            table[cell][ds] = agg(vals)

    hdr = {"trifeatures": "Avg"}
    hdr.update({d: HEADLINE[d][1] for d in datasets[1:]})
    w = max(len(c) for c in cells) + 2
    print("\n" + "=" * 78)
    print("TABLE 1 -- every dataset, one headline number per cell (mean ± sd over seeds)")
    print("=" * 78)
    print(" " * w + "".join(f"{ds[:13]:>14}" for ds in datasets))
    print(" " * w + "".join(f"{hdr[ds]:>14}" for ds in datasets))
    print("-" * (w + 14 * len(datasets)))
    for cell in cells:
        print(f"{cell:<{w}}" + "".join(
            f"{fmt(*table[cell][ds]):>14}"
            for ds in datasets))
    print("\nTrifeatures Avg = (R + S + (U1+U2)/2)/3, R and U from the unbiased arm and S"
          "\nfrom the biased one. Other columns are the joint-mask probe of that dataset.")

    # ---- Trifeatures detail ----
    print("\n" + "=" * 78)
    print("TABLE 2 -- Trifeatures only: the four components behind that Avg")
    print("=" * 78)
    print(f"{'cell':<{w}}" + "".join(f"{c:>14}" for c in ("R", "U1", "U2", "S", "Avg")))
    print(f"{'':<{w}}" + "".join(f"{TRI_ARM.get(c,''):>14}" for c in ("R", "U1", "U2", "S")) + f"{'':>14}")
    print("-" * (w + 14 * 5))
    for cell in cells:
        if not tri_comps.get(cell):
            continue
        line = f"{cell:<{w}}"
        for comp in ("R", "U1", "U2", "S"):
            line += f"{fmt(*agg(tri_comps[cell].get(comp, []))):>14}"
        line += f"{fmt(*agg(tri_avg.get(cell, []))):>14}"
        print(line)
    print("\nChance: R and U are 10-way -> 10.0; S is balanced accuracy -> 50.0.")

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            wtr = csv.writer(f)
            wtr.writerow(["dataset", "family", "cell", "arm", "seed", "metric", "value", "run"])
            for r in rows:
                for k, v in r["metrics"].items():
                    if not k.startswith("_") and isinstance(v, (int, float)):
                        wtr.writerow([r["dataset"], r["family"], r["cell"], r["arm"],
                                      r["seed"], k, v, r["run"]])
        print(f"\ntidy dump -> {a.csv}")
    print(f"\n{len(rows)} runs read")
    return 0


if __name__ == "__main__":
    sys.exit(main())
