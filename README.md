# ReMM: What to Regularize in Multimodal Self-Supervised Learning?

This repository writes multimodal self-supervised objectives as

```math
\mathcal{L} = \mathcal{L}_{\text{align}} + \lambda\,\mathcal{L}_{\text{reg}},
```

where $`\mathcal{L}_{\text{align}}`$ aligns unimodal and multimodal embeddings across augmented views, and $`\mathcal{L}_{\text{reg}}`$ prevents collapse. It is a fork of [CoMM](https://arxiv.org/abs/2409.07402), which remains a case of the framework. The study replaces CoMM's regularizer by other contrastive candidate sets, by Gaussian regularizers (SIGReg, VISReg) and by self-distillation (MM-DINO, MM-BYOL), measures the redundancy, uniqueness and synergy each one retains, and proposes **ReMM** (a **Re**gularizer for **M**ulti**M**odal learning), which assigns a kernel-density contrastive term and SIGReg to separate halves of the projected embedding.

- [Installation](#installation)
- [Data](#data)
- [Running experiments](#running-experiments)
- [Experiments of the paper](#experiments-of-the-paper)
- [Analysis](#analysis)
- [Outputs](#outputs)

## Installation

After cloning the repository:
```sh
cd ReMM
conda env create -f environment.yml
conda activate multimodal
```

Runs log to [Weights & Biases](https://wandb.ai) under the project `ReMM`. Run `wandb login` once, or set `WANDB_MODE=offline` (or `disabled`) to keep the logs local.

Every run writes its checkpoints under `results/` inside the repository, so place the clone on a filesystem with room for them.

## Data

All entry points read their dataset paths from `dataset/catalog.json`. Write it for your machine with:

```sh
python scripts/configure_catalog.py --root /path/to/data
```

which expects the layout below under `--root`. Any dataset stored elsewhere can be pointed at directly, e.g. `--path mmimdb=/scratch/mmimdb`. Use `--dry-run` to print the catalog and flag missing paths without writing it.

```
<root>/
├── trifeatures/                 generated on first use
├── multibench/
│   ├── mosi_data.pkl
│   ├── humor.pkl                UR-FUNNY
│   └── sarcasm.pkl              MUStARD
├── hateful_memes/
│   ├── img/
│   ├── train.jsonl
│   ├── dev.jsonl
│   └── test.jsonl
└── mmimdb/
    ├── split.json
    └── dataset/                 <id>.json and <id>.jpeg
```

**Bimodal Trifeatures** is rendered by `dataset/trifeatures.py` the first time it is instantiated. Generate it once before launching concurrent seeds, which would otherwise race to write the same files:

```sh
python -c "import json; from dataset.trifeatures import Trifeatures; \
           Trifeatures(json.load(open('dataset/catalog.json'))['trifeatures']['path'])"
```

**MultiBench** (MOSI, UR-FUNNY, MUStARD) uses the pre-extracted feature pickles:

```sh
bash scripts/fetch_multibench.sh /path/to/data/multibench mosi humor sarcasm
```

**Hateful Memes** is the official release of [Kiela et al. (2020)](https://arxiv.org/abs/2005.04790), extracted into `<root>/hateful_memes/`. The `test` split has no labels, so the linear probe is fitted on `train` and evaluated on `dev`.

**MM-IMDb** ([Arevalo et al., 2017](https://arxiv.org/abs/1702.01992)):

```sh
wget https://archive.org/download/mmimdb/mmimdb.tar.gz
tar xzf mmimdb.tar.gz -C /path/to/data
```

**Frozen pre-trained encoders.** Hateful Memes and MM-IMDb use a frozen CLIP ViT-B/32 and a multilingual Sentence-BERT, downloaded into the Hugging Face cache. The FactorCL baselines fine-tune `openai/clip-vit-base-patch32` instead. Set `HF_HOME` to a location with enough space, and fill the cache once before launching concurrent seeds:

```sh
export HF_HOME=/path/to/hf_cache
python -c "import timm; timm.create_model('vit_base_patch32_clip_224.openai', pretrained=True); \
           from sentence_transformers import SentenceTransformer; \
           SentenceTransformer('clip-ViT-B-32-multilingual-v1'); \
           from transformers import CLIPModel; CLIPModel.from_pretrained('openai/clip-vit-base-patch32')"
```

## Running experiments

Every experiment goes through one launcher, [`scripts/run_cell.sh`](scripts/run_cell.sh). A **cell** is one configuration of the objective, and the launcher runs all the seeds of a cell concurrently on one GPU.

```sh
bash scripts/run_cell.sh <dataset> <family> <a> <b> <c> "<seeds>" [arm]
```

| Family | `a` | `b` | `c` |
|---|---|---|---|
| `remm` | alignment (`cosine`, `mse`) | regularizer | λ |
| `mmsd` | objective (`dino`, `byol`) | `-` | `-` |
| `fcl` | variant (`simclr`, `cross_self`, `cross_self_fact`, `factorcl`) | `-` | `-` |

For example, CoMM on the biased arm of Trifeatures with five seeds:

```sh
bash scripts/run_cell.sh trifeatures remm cosine neg-samples 1.0 "1 7 42 1234 2026" biased
```

The same line works with `sbatch` in place of `bash`. Submit from the repository root, and create the log directory first:

```sh
mkdir -p slurm_out
sbatch -J tri_comm_biased scripts/run_cell.sh trifeatures remm cosine neg-samples 1.0 "1 7 42 1234 2026" biased
```

The script requests 1 GPU, 32 CPUs, 200 GB of memory and 24 hours, which fits five concurrent seeds in every experiment below, except where noted there. Flags given to `sbatch` override these defaults, and cluster-specific options (partition, QoS, account) go there as well, e.g. `sbatch --partition=gpu --qos=normal scripts/run_cell.sh ...`.

**Datasets:** `trifeatures`, `mosi`, `humor` (UR-FUNNY), `sarcasm` (MUStARD), `hateful_memes`, `mmimdb`. Trifeatures also takes the arm, `biased` (synergy) or `unbiased` (redundancy and uniqueness).

**Regularized cells** (`remm` family), with the names used in the paper:

| Alignment | Regularizer | λ | Paper |
|---|---|---|---|
| `cosine` | `neg-samples` | `1.0` | CR (CoMM's regularizer, NT-Xent candidate set) |
| `cosine` | `neg-samples-dcl` | `1.0` | CR-DCL |
| `cosine` | `neg-samples-cross` | `1.0` | CR-Cross (CLIP candidate set) |
| `cosine` | `neg-samples-dcl-cross` | `1.0` | CR-DCL-Cross |
| `mse` | `sigreg` | `0.05` | SIGReg |
| `mse` | `sigreg-permask` | `0.05` | SIGReg-Inter (SIGReg per mask) |
| `mse` | `visreg` | `9.0` | VISReg |
| `mse` | `neg-samples` | `1.0` | CR<sub>KDE</sub> (alignment control) |
| `mse` | `neg-samples-dcl` | `1.0` | CR-DCL<sub>KDE</sub> (alignment control, diverges) |
| `mse` | `neg-samples-cross` | `1.0` | CR-Cross<sub>KDE</sub> (alignment control) |
| `mse` | `mix-sigreg-neg-samples` | `1.0` | Mix (both terms on the whole embedding) |
| `mse` | `mix-sigreg-neg-samples-cross` | `1.0` | Mix-Cross |
| `mse` | `split-sigreg-neg-samples` | `1.0` | ReMM (kernel term on one half, SIGReg on the other) |
| `mse` | `split-sigreg-neg-samples-cross` | `1.0` | ReMM-Cross |

The λ values reproduce the regularization-to-alignment ratio of each original method. The composite regularizers weight their two terms by `mix_rho` (0.95 in `configs/model/remm.yaml`).

**Self-distillation** (`mmsd` family). The configuration of the paper takes these overrides, passed through `PROTOS` and `HYDRA_EXTRA`:

```sh
# MM-DINO: 256 prototypes on the shared projector, last layer frozen for 5 epochs
DINO="model.model.ema_base=0.99 model.model.bidirectional=true model.model.unimodal_to_joint=false \
      +model.model.predictor_kwargs.n_layers=0 model.model.freeze_last_layer_epochs=5 +group_suffix=p256f5e99spjtu"
# MM-BYOL
BYOL="model.model.ema_base=0.99 model.model.bidirectional=true model.model.unimodal_to_joint=false +group_suffix=e99jtu"

PROTOS=256 HYDRA_EXTRA="$DINO" sbatch -J mosi_dino scripts/run_cell.sh mosi mmsd dino - - "1 7 42 1234 2026"
```

**FactorCL and its baselines** (`fcl` family) follow the authors' recipe end to end (encoders, objective, optimizer, epochs and batch size, in `configs/model/fcl.yaml`): one encoder per modality, no fusion module, and the linear probe on the concatenated encoder outputs. Only the splits, the probe and the seeds are this study's.

**Several cells in one job.** Set `CELLS` to a list of `<family>:<a>:<b>:<c>` entries, or to the groups below, and pass `-` for the positional cell. Cells run one after another, and `HYDRA_EXTRA` applies to all of them.

| Group | Cells |
|---|---|
| `@negsamples` | the four `cosine` contrastive variants |
| `@negsamples-a` | `neg-samples`, `neg-samples-dcl` |
| `@negsamples-b` | `neg-samples-cross`, `neg-samples-dcl-cross` |
| `@gauss` | `sigreg`, `sigreg-permask`, `visreg` |
| `@align` | the three `mse` alignment controls |
| `@composite` | Mix, ReMM |
| `@composite-cross` | Mix-Cross, ReMM-Cross |
| `@distill` | MM-DINO, MM-BYOL |
| `@fcl` | the four FactorCL variants |

```sh
CELLS="@negsamples @gauss" sbatch -J mosi scripts/run_cell.sh mosi - - - - "1 7 42 1234 2026"
```

**Environment variables:**

| Variable | Default | |
|---|---|---|
| `CONDA_ENV` | `multimodal` | conda environment to activate; `''` uses the python already on `PATH` |
| `CONDA_BASE` | `conda info --base` | conda installation, if `conda` is not on `PATH` inside the job |
| `REPO_DIR` | script's parent, or the `sbatch` submit directory | repository root |
| `HF_HOME` | Hugging Face default | cache of the frozen encoders |
| `PROBE_EVERY` | every epoch | period of the intermediate linear probes, in epochs |
| `HYDRA_EXTRA` | — | extra Hydra overrides, space separated |
| `PROTOS` | `2048` | output width of the self-distillation heads (`mmsd` only) |
| `EPOCHS` | `100` | pre-training epochs (`fcl` uses the authors' own) |
| `MAX_PAR` | `5` | seeds run at once |
| `WORKERS` | 6 for image-text datasets, 4 otherwise | data loader workers per seed |
| `RESUME` | `0` | `1` continues every run from its last checkpoint |
| `DRY_RUN` | `0` | `1` prints the commands without running them |

The reported numbers always come from the linear probe of the final weights, run by `trainer.test`. The intermediate probes only draw learning curves, and are expensive on Trifeatures, where each epoch probes 4 tasks × 3 masks. Setting `PROBE_EVERY` above the number of epochs skips them without changing any result.

Learning rate, weight decay and batch size come from each dataset's train config (`configs/train_*.yaml`). Change them through `HYDRA_EXTRA` only for an ablation, together with a `+group_suffix=<name>`, which is appended to the run name so that those runs stay apart from the reference ones.

**Resuming.** If a job reaches its time limit, resubmit it with `RESUME=1` and the same arguments. Each seed continues from its last checkpoint and logs into its original W&B run. The launcher refuses a seed whose checkpoint it cannot find, rather than retraining it from scratch.

## Experiments of the paper

All experiments use the seeds `1 7 42 1234 2026`, and are launched from the repository root with the `DINO` and `BYOL` overrides defined above:

```sh
SEEDS="1 7 42 1234 2026"
mkdir -p slurm_out
```

**Bimodal Trifeatures.** Main table, alignment control, composite regularizers and self-distillation, on both arms:

```sh
for arm in biased unbiased; do
  for group in @negsamples-a @negsamples-b @gauss @align @composite @composite-cross; do
    CELLS="$group" PROBE_EVERY=1000 sbatch -J tri_${group#@}_${arm} \
      scripts/run_cell.sh trifeatures - - - - "$SEEDS" $arm
  done
  PROBE_EVERY=1000 PROTOS=256 HYDRA_EXTRA="$DINO" sbatch -J tri_dino_${arm} \
    scripts/run_cell.sh trifeatures mmsd dino - - "$SEEDS" $arm
  PROBE_EVERY=1000 PROTOS=256 HYDRA_EXTRA="$BYOL" sbatch -J tri_byol_${arm} \
    scripts/run_cell.sh trifeatures mmsd byol - - "$SEEDS" $arm
done
```

Uniqueness and redundancy are read from the `unbiased` arm and synergy from the `biased` one.

**MultiBench** (MOSI, UR-FUNNY, MUStARD):

```sh
for ds in mosi humor sarcasm; do
  CELLS="@negsamples @gauss @composite @composite-cross" PROBE_EVERY=1000 \
    sbatch -J $ds scripts/run_cell.sh $ds - - - - "$SEEDS"
  PROBE_EVERY=1000 PROTOS=256 HYDRA_EXTRA="$DINO" sbatch -J ${ds}_dino scripts/run_cell.sh $ds mmsd dino - - "$SEEDS"
  PROBE_EVERY=1000 PROTOS=256 HYDRA_EXTRA="$BYOL" sbatch -J ${ds}_byol scripts/run_cell.sh $ds mmsd byol - - "$SEEDS"
done
```

**Hateful Memes and MM-IMDb** (CoMM's protocol: frozen encoders, 15% token masking on text):

```sh
for ds in hateful_memes mmimdb; do
  for group in @negsamples-a @negsamples-b @gauss @composite @composite-cross; do
    CELLS="$group" PROBE_EVERY=1000 sbatch -J ${ds}_${group#@} scripts/run_cell.sh $ds - - - - "$SEEDS"
  done
  PROBE_EVERY=1000 PROTOS=256 HYDRA_EXTRA="$DINO" sbatch -J ${ds}_dino scripts/run_cell.sh $ds mmsd dino - - "$SEEDS"
  PROBE_EVERY=1000 PROTOS=256 HYDRA_EXTRA="$BYOL" sbatch -J ${ds}_byol scripts/run_cell.sh $ds mmsd byol - - "$SEEDS"
done
```

MM-IMDb decodes its full-resolution posters on the CPU, which makes it far slower than the other datasets. If its jobs reach the time limit, run fewer seeds per job with more loader workers each (e.g. `MAX_PAR=1 WORKERS=28` with one seed), and continue the runs across jobs with `RESUME=1`.

**FactorCL baselines** on Hateful Memes and MM-IMDb. The baseline numbers of MOSI, UR-FUNNY and MUStARD are those reported by FactorCL. Each checkpoint of a fine-tuned CLIP takes ~2 GB, so checkpointing is turned off:

```sh
for ds in hateful_memes mmimdb; do
  CELLS="@fcl" PROBE_EVERY=1000 HYDRA_EXTRA="+trainer.enable_checkpointing=false" \
    sbatch -J ${ds}_fcl scripts/run_cell.sh $ds - - - - "$SEEDS"
done
```

**Ablation of ρ** in the composite regularizers, on both arms of Trifeatures (ρ = 0.95 is the reference run):

```sh
for arm in biased unbiased; do
  for rho in 0.5 0.75 0.92 0.98; do
    CELLS="@composite @composite-cross" PROBE_EVERY=1000 \
    HYDRA_EXTRA="model.model.loss_kwargs.mix_rho=$rho +group_suffix=rho$rho" \
      sbatch -J tri_rho${rho}_${arm} scripts/run_cell.sh trifeatures - - - - "$SEEDS" $arm
  done
done
```

**Ablation of self-distillation.** The variants of MM-DINO and MM-BYOL change the same keys as the `DINO` and `BYOL` overrides (`ema_base`, `bidirectional`, `unimodal_to_joint`, `freeze_last_layer_epochs`, `predictor_lr_mult`, `PROTOS`), each with its own `+group_suffix`.

**Batch-size ablation** (not reported in the paper), on MOSI and UR-FUNNY. Every batch size drops the last incomplete batch of each epoch (`drop_last=true`), so that every step uses exactly `B` samples. The default protocol keeps that batch, so `B=64` runs here separately from the main table. The cost of a cell grows as the batch shrinks, since an epoch takes more steps, so the cells are grouped differently per batch size to fit 24-hour jobs. Measured on one H100 with five concurrent seeds:

| Batch size | MOSI | UR-FUNNY |
|---|---|---|
| 4 | 7 cells in one job (~16 h) | one cell per job (12–15 h each) |
| 16 | 7 cells in one job (~4.5 h) | `@negsamples` (~13 h) and `@gauss` (~11 h) in two jobs |
| 64 | 7 cells in one job (~2 h) | 7 cells in one job (~7 h) |
| 256 | 7 cells in one job (~1.5 h) | 7 cells in one job (~2.5 h) |
| 1024 | — | 7 cells, seeds split 3 + 2 over two jobs |

```sh
# bs <dataset> <batch size> <cells> <job name> [seeds]
bs() {
  CELLS="$3" PROBE_EVERY=1000 \
  HYDRA_EXTRA="data.data_module.batch_size=$2 +data.data_module.drop_last=true +group_suffix=bs$2" \
    sbatch -J "$4" scripts/run_cell.sh "$1" - - - - "${5:-$SEEDS}"
}

for B in 4 16 64 256; do bs mosi $B "@negsamples @gauss" mosi_bs$B; done
for B in 64 256; do bs humor $B "@negsamples @gauss" humor_bs$B; done
bs humor 16 "@negsamples" humor_bs16_negs
bs humor 16 "@gauss" humor_bs16_gauss
for cell in cosine:neg-samples:1.0 cosine:neg-samples-dcl:1.0 cosine:neg-samples-cross:1.0 \
            cosine:neg-samples-dcl-cross:1.0 mse:sigreg:0.05 mse:sigreg-permask:0.05 mse:visreg:9.0; do
  bs humor 4 "remm:$cell" "humor_bs4_$(echo $cell | cut -d: -f2)"
done
```

At `B=1024` the five seeds do not fit together in the memory of one 80 GB GPU, so they are split over two jobs:

```sh
for seeds in "42 1234 2026" "1 7"; do
  bs humor 1024 "@negsamples @gauss" humor_bs1024 "$seeds"
done
```

## Analysis

The scripts in [`analysis/`](analysis/) read the finished runs under `results/`:

| Script | |
|---|---|
| `harvest.py` | collects the probe metrics of every finished run into summary tables, one row per configuration |
| `embedding_spectrum.py` | spectrum (participation ratio, effective rank) of the representation the probe reads, on Trifeatures |
| `geometry.py` | geometry of the final Trifeatures representations: spectrum, uniformity, Gaussianity, modality gap, CKA, additivity of the joint embedding, instance discrimination and diagnostic probes, per mask (metrics defined in `evaluation/geometry_metrics.py`) |

The same geometry can be tracked during pre-training on Trifeatures by listing the epochs to measure, e.g. `HYDRA_EXTRA="+geometry_epochs=[0,1,2,5,10,20,50,100]"`. Each run then writes `geometry.jsonl` in its run directory and logs the metrics to W&B under `geometry/`.

## Outputs

Every run writes to `results/<timestamp>_<run name>/`, where the run name encodes the dataset, the cell, the arm, the `group_suffix` and the seed, e.g. `trifeatures_ReMM_mse_sigreg_0.05_biased_s42`, `mosi_MMSD_dino_aug-default_p256f5e99spjtu_s42` or `mmimdb_FCL_factorcl_s42`. The last checkpoint is kept for resuming. The probe metrics are logged to W&B as `<metric>_<task>_<mask>`, where the mask is `both` (joint embedding), `mod1` or `mod2`:

| Dataset | Reported metric |
|---|---|
| Trifeatures | `acc1_share_both` (R), `acc1_unique1_both`, `acc1_unique2_both` (U), `acc1_synergy_both` (S) |
| MOSI, UR-FUNNY, MUStARD | `acc1_<dataset>_both`, with `<dataset>` as passed to the launcher |
| Hateful Memes | `roc_auc_hateful_memes_both` |
| MM-IMDb | `f1_mean_mmimdb_both` (macro F1), `f1_weighted_mmimdb_both` (weighted F1) |

## Acknowledgements

This code builds on the implementation of CoMM, whose original notebooks remain in [`demo/`](demo/):

    @inproceedings{dufumier_castillo2025,
        title={What to align in multimodal contrastive learning?},
        author={Dufumier, Benoit and Castillo-Navarro, Javiera and Tuia, Devis and Thiran, Jean-Philippe},
        booktitle={International Conference on Learning Representations},
        year={2025}
    }
