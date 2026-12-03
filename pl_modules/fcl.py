"""FactorCL (Liang et al., NeurIPS 2023) and the self-supervised baselines of its Tables 2 and 6.

Ported from github.com/pliang279/FactorCL (MIT License, Copyright (c) 2023 Paul Liang): the
critics, the SupCon loss, the MultiBench augmentation and FactorCL-SSL follow
`critic_objectives.py` and `multibench_model.py`; the image-text setting follows `IRFL_model.py`
and its notebook. Every variant keeps the authors' architecture -- one encoder per modality and
no fusion -- and the probe reads the concatenation of the per-modality representations:

  simclr           cross-modal NT-Xent between the two modalities (their `SupConModel` without
                   labels); the probe reads the encoders
  cross_self       the same, plus NT-Xent between each modality and its augmentation, on one
                   encoder per modality; the probe reads the encoders
  cross_self_fact  the cross and the self objectives on separate encoders per modality, which is
                   how FactorCL describes this baseline; the probe reads both
  factorcl         FactorCL-SSL; on MultiBench the probe reads the five heads of each modality
                   (their `get_embedding`), on image-text the encoders (their IRFL code)

The authors released no code for the two Cross+Self baselines, so they are built from the
SimCLR loss of their `SupConModel`. Their IRFL FactorCL-SSL feeds `club_x1x2_cond` the
unaugmented embedding twice; this port uses the augmented one, as their MultiBench code does.
"""
import math
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
from omegaconf import DictConfig
from torch import nn
from torch.nn import functional as F

from pl_modules.base import BaseModel

VARIANTS = ("simclr", "cross_self", "cross_self_fact", "factorcl")


def mlp(dim, hidden_dim, output_dim, layers, activation="relu"):
    act = {"relu": nn.ReLU, "tanh": nn.Tanh}[activation]
    seq = [nn.Linear(dim, hidden_dim), act()]
    for _ in range(layers):
        seq += [nn.Linear(hidden_dim, hidden_dim), act()]
    seq += [nn.Linear(hidden_dim, output_dim)]
    return nn.Sequential(*seq)


def mlp_head(dim_in, feat_dim):
    return nn.Sequential(nn.Linear(dim_in, dim_in), nn.ReLU(inplace=True), nn.Linear(dim_in, feat_dim))


def _tile(x, y):
    n = y.shape[0]
    return x.unsqueeze(0).repeat((n, 1, 1)), y.unsqueeze(1).repeat((1, n, 1)), n


class InfoNCECritic(nn.Module):
    """Concat critic; returns the negative InfoNCE lower bound of I(x; y)."""

    def __init__(self, a_dim, b_dim, hidden_dim, layers, activation="relu"):
        super().__init__()
        self._f = mlp(a_dim + b_dim, hidden_dim, 1, layers, activation)

    def forward(self, x, y):
        x_tile, y_tile, n = _tile(x, y)
        t0 = self._f(torch.cat([x, y], dim=-1))
        t1 = self._f(torch.cat([x_tile, y_tile], dim=-1))
        return -(t0.mean() - (t1.logsumexp(dim=1).mean() - np.log(n)))


class CLUBInfoNCECritic(nn.Module):
    """NCE-CLUB: `forward` is the upper bound the encoders minimise, `learning_loss` the InfoNCE
    objective that fits the critic itself."""

    def __init__(self, a_dim, b_dim, hidden_dim, layers, activation="relu"):
        super().__init__()
        self._f = mlp(a_dim + b_dim, hidden_dim, 1, layers, activation)

    def _scores(self, x, y):
        x_tile, y_tile, n = _tile(x, y)
        return self._f(torch.cat([y, x], dim=-1)), self._f(torch.cat([y_tile, x_tile], dim=-1)), n

    def forward(self, x, y):
        t0, t1, _ = self._scores(x, y)
        return t0.mean() - t1.mean()

    def learning_loss(self, x, y):
        t0, t1, n = self._scores(x, y)
        return -(t0.mean() - (t1.logsumexp(dim=1).mean() - np.log(n)))


class SupConLoss(nn.Module):
    """SupCon without labels, i.e. SimCLR's NT-Xent over features of shape [bsz, n_views, dim].
    The features are not normalised, as in their `SupConModel`."""

    def __init__(self, temperature: float = 0.07, base_temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features):
        bsz, n_views = features.shape[:2]
        contrast = torch.cat(torch.unbind(features, dim=1), dim=0)
        logits = contrast @ contrast.T / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()
        mask = torch.eye(bsz, device=features.device).repeat(n_views, n_views)
        logits_mask = torch.ones_like(mask).scatter(
            1, torch.arange(bsz * n_views, device=features.device).view(-1, 1), 0)
        mask = mask * logits_mask
        log_prob = logits - torch.log((torch.exp(logits) * logits_mask).sum(1, keepdim=True))
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss.view(n_views, bsz).mean()


def _permute(x):
    return x[torch.randperm(x.shape[0], device=x.device)]


def _noise(x):
    return x + torch.randn_like(x) * 0.1


def _drop(x):
    x = x.clone()
    x[np.random.choice(x.shape[0], x.shape[0] // 5, replace=False)] = 0.0
    return x


def augment_single(x_batch):
    """One augmented copy of a batch of padded sequences: each sample gets one of permute /
    noise / drop 20% of the steps / identity along its time axis."""
    v = x_batch.clone()
    transforms = (_permute, _noise, _drop, lambda x: x)
    for i in range(v.shape[0]):
        v[i] = transforms[np.random.choice(4)](v[i])
    return v


class CLIPImageTower(nn.Module):
    """Image side of a Hugging Face `CLIPModel`: the projected 512-d `image_embeds`, L2-normalised
    as `CLIPModel.forward` returns them to their code (`get_image_features` does not)."""

    def __init__(self, clip):
        super().__init__()
        self.clip = clip

    def forward(self, pixel_values):
        return F.normalize(self.clip.get_image_features(pixel_values=pixel_values), dim=-1)


class CLIPTextTower(nn.Module):
    """Text side of a Hugging Face `CLIPModel`: tokenizes raw strings (truncated to CLIP's 77
    positions) and returns the projected, L2-normalised 512-d `text_embeds`."""

    def __init__(self, clip, tokenizer):
        super().__init__()
        self.clip = clip
        self.tokenizer = tokenizer

    def forward(self, texts):
        tok = self.tokenizer(list(texts), padding=True, truncation=True, max_length=77,
                             return_tensors="pt").to(self.clip.device)
        return F.normalize(self.clip.get_text_features(input_ids=tok.input_ids,
                                                       attention_mask=tok.attention_mask), dim=-1)


def clip_encoders(name: str) -> List[nn.Module]:
    """Both towers of one freshly loaded CLIP. The objective keeps pre-training them, without labels,
    as their IRFL code does; the probe then reads them frozen."""
    from transformers import CLIPModel, CLIPTokenizer
    clip = CLIPModel.from_pretrained(name, local_files_only=True)
    return [CLIPImageTower(clip), CLIPTextTower(clip, CLIPTokenizer.from_pretrained(name, local_files_only=True))]


def fcl_setup(cfg: DictConfig, dataset: str):
    """Apply the authors' recipe for `dataset` (batch size, epochs, encoders, learning rate) to
    `cfg` and return the model kwargs, the pre-training data-module kwargs and the probe's
    data-module kwargs. `+fcl_epochs` overrides the epochs, for smoke tests."""
    from models.transformer import Transformer
    variant = str(cfg.model.model.variant)
    if variant not in VARIANTS:
        raise ValueError(f"Unknown FactorCL variant '{variant}', expected one of {VARIANTS}")
    recipe = cfg.model.recipes[dataset]
    family = recipe.factorcl if variant == "factorcl" else recipe.nce
    cfg.data.data_module.batch_size = int(recipe.batch_size)
    cfg.trainer.max_epochs = int(cfg.get("fcl_epochs") or family.epochs)
    n_sets = 2 if variant == "cross_self_fact" else 1
    if "clip" in recipe:
        sets = [clip_encoders(recipe.clip) for _ in range(n_sets)]
        dims = [sets[0][0].clip.config.projection_dim] * 2
        # simclr trains on the plain pairs; the self terms see their crop augmentation, and
        # FactorCL-SSL their "unique" one, which drops the crop.
        aug = {"simclr": "none", "factorcl": "unique"}.get(variant, "crop")
        model_kwargs = dict(probe="encoder", augment_in_model=False)
        data_kwargs, sup_kwargs = dict(preprocess="clip", fcl_aug=aug), dict(preprocess="clip")
    else:
        n_features = [int(e.n_features) for e in cfg[dataset].encoders]
        dims = [int(d) for d in family.dims]
        sets = [[Transformer(n, d, max_seq_length=50, positional_encoding=False, return_seq=False,
                             norm_first=False) for n, d in zip(n_features, dims)]
                for _ in range(n_sets)]
        model_kwargs = dict(probe="heads", augment_in_model=True)
        data_kwargs, sup_kwargs, aug = {}, {}, "in-model"
    model_kwargs.update(encoders=sets[0], feat_dims=dims, lr=float(family.lr))
    if n_sets == 2:
        model_kwargs["self_encoders"] = sets[1]
    print(f"[fcl] {dataset} {variant}: batch {cfg.data.data_module.batch_size} "
          f"epochs {cfg.trainer.max_epochs} Adam lr {family.lr} dims {dims} "
          f"augmentation {aug} probe {model_kwargs['probe']}")
    return model_kwargs, data_kwargs, sup_kwargs


class FCL(BaseModel):
    """One of the four objectives above on two modality encoders, without fusion."""

    def __init__(self,
                 variant: str,
                 encoders: List[nn.Module],
                 feat_dims: List[int],
                 lr: float,
                 optim_kwargs: Dict,
                 self_encoders: Optional[List[nn.Module]] = None,
                 probe: str = "encoder",
                 augment_in_model: bool = False,
                 temperature: float = 0.5,
                 critic_hidden_dim: int = 512,
                 critic_layers: int = 1,
                 num_club_iter: int = 1):
        """
        Args:
            variant: simclr | cross_self | cross_self_fact | factorcl
            encoders: one encoder per modality, each mapping its input to a (batch, dim) tensor
            feat_dims: output width of each encoder
            lr: Adam learning rate, constant, for every parameter (and the CLUB critics)
            optim_kwargs: unused; the recipe's optimizer replaces the study's
            self_encoders: the second set of encoders of cross_self_fact
            probe: "heads" makes factorcl's probe read its five heads per modality (MultiBench)
            augment_in_model: augment the batch here (MultiBench sequences) instead of reading
                the dataset's augmented view (images and text)
            temperature: NT-Xent temperature of the SimCLR-style losses
            critic_hidden_dim, critic_layers: FactorCL's MLP critics
            num_club_iter: critic updates of the CLUB terms per step
        """
        super().__init__(optim_kwargs)
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'")
        if (variant == "cross_self_fact") != (self_encoders is not None):
            raise ValueError("cross_self_fact, and only it, needs `self_encoders`")
        self.automatic_optimization = False
        self.variant = variant
        self.lr = lr
        self.probe = probe
        self.augment_in_model = augment_in_model
        self.num_club_iter = num_club_iter
        self.encoders = nn.ModuleList(encoders)
        self.self_encoders = nn.ModuleList(self_encoders) if self_encoders is not None else None
        d1, d2 = feat_dims
        if variant == "factorcl":
            crit = lambda cls, a, b: cls(a, b, critic_hidden_dim, critic_layers)
            pair = lambda: nn.ModuleList([mlp_head(d1, d1), mlp_head(d2, d2)])
            self.heads = nn.ModuleDict(dict(
                infonce_x1x2=pair(), club_x1x2=pair(), infonce_x1x2_cond=pair(), club_x1x2_cond=pair(),
                infonce_x1y=mlp_head(d1, d1), infonce_x2y=mlp_head(d2, d2)))
            self.critics = nn.ModuleDict(dict(
                infonce_x1x2=crit(InfoNCECritic, d1, d2),
                club_x1x2=crit(CLUBInfoNCECritic, d1, d2),
                infonce_x1y=crit(InfoNCECritic, d1, d1),
                infonce_x2y=crit(InfoNCECritic, d2, d2),
                infonce_x1x2_cond=crit(InfoNCECritic, 2 * d1, 2 * d2),
                club_x1x2_cond=crit(CLUBInfoNCECritic, 2 * d1, 2 * d2)))
        else:
            self.nce = SupConLoss(temperature=temperature)
            self.heads_cross = nn.ModuleList([mlp_head(d1, d1), mlp_head(d2, d2)])
            if variant != "simclr":
                self.heads_self = nn.ModuleList([mlp_head(d1, d1), mlp_head(d2, d2)])

    @staticmethod
    def _embed(encoders, x):
        return [enc(xi) for enc, xi in zip(encoders, x)]

    def _views(self, batch):
        if self.augment_in_model:
            x, _ = batch
            return list(x), [augment_single(xi) for xi in x]
        x, x_aug = batch
        return list(x), list(x_aug)

    def _cond(self, heads, e, e_aug):
        return [torch.cat([heads[i](e[i]), heads[i](e_aug[i])], dim=1) for i in range(2)]

    def _losses(self, x, x_aug):
        if self.variant == "factorcl":
            e, e_aug = self._embed(self.encoders, x), self._embed(self.encoders, x_aug)
            h, c = self.heads, self.critics
            out = dict(
                nce_x1x2=c.infonce_x1x2(h.infonce_x1x2[0](e[0]), h.infonce_x1x2[1](e[1])),
                club_x1x2=c.club_x1x2(h.club_x1x2[0](e[0]), h.club_x1x2[1](e[1])),
                nce_x1x1aug=c.infonce_x1y(h.infonce_x1y(e[0]), h.infonce_x1y(e_aug[0])),
                nce_x2x2aug=c.infonce_x2y(h.infonce_x2y(e[1]), h.infonce_x2y(e_aug[1])),
                nce_x1x2_cond=c.infonce_x1x2_cond(*self._cond(h.infonce_x1x2_cond, e, e_aug)),
                club_x1x2_cond=c.club_x1x2_cond(*self._cond(h.club_x1x2_cond, e, e_aug)))
        else:
            e = self._embed(self.encoders, x)
            out = dict(cross=self.nce(torch.stack([h(z) for h, z in zip(self.heads_cross, e)], dim=1)))
            if self.variant != "simclr":
                enc = self.encoders if self.variant == "cross_self" else self.self_encoders
                e_self = e if self.variant == "cross_self" else self._embed(enc, x)
                e_aug = self._embed(enc, x_aug)
                for i in range(2):
                    out[f"self{i + 1}"] = self.nce(torch.stack(
                        [self.heads_self[i](e_self[i]), self.heads_self[i](e_aug[i])], dim=1))
        out["loss"] = sum(out.values())
        return out

    def _club_learning_loss(self, x, x_aug):
        """Fits the CLUB critics on embeddings recomputed after the encoders' step, as their
        `learning_loss`; only the critics receive gradients."""
        with torch.no_grad():
            e, e_aug = self._embed(self.encoders, x), self._embed(self.encoders, x_aug)
            h = self.heads
            plain = (h.club_x1x2[0](e[0]), h.club_x1x2[1](e[1]))
            cond = self._cond(h.club_x1x2_cond, e, e_aug)
        return self.critics.club_x1x2.learning_loss(*plain) + self.critics.club_x1x2_cond.learning_loss(*cond)

    def configure_optimizers(self):
        club = [p for n, p in self.named_parameters() if n.startswith("critics.club")]
        club_ids = {id(p) for p in club}
        main = torch.optim.Adam([p for p in self.parameters() if id(p) not in club_ids], lr=self.lr)
        return [main, torch.optim.Adam(club, lr=self.lr)] if club else main

    def training_step(self, batch, batch_idx):
        x, x_aug = self._views(batch)
        opts = self.optimizers()
        opt = opts[0] if isinstance(opts, list) else opts
        out = self._losses(x, x_aug)
        if not math.isfinite(out["loss"].item()):
            print("Loss is {}, stopping training".format(out["loss"].item()))
            sys.exit(1)
        opt.zero_grad()
        self.manual_backward(out["loss"])
        opt.step()
        if self.variant == "factorcl":
            for _ in range(self.num_club_iter):
                club_loss = self._club_learning_loss(x, x_aug)
                opts[1].zero_grad()
                self.manual_backward(club_loss)
                opts[1].step()
            out["club_learning_loss"] = club_loss
        self.log_dict({k: v.detach() for k, v in out.items()}, on_step=True, sync_dist=True, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        out = self._losses(*self._views(batch))
        self.log_dict({f"val_{k}": v for k, v in out.items()}, on_epoch=True, sync_dist=True)

    def test_step(self, batch, batch_idx):
        out = self._losses(*self._views(batch))
        self.log_dict({f"test_{k}": v for k, v in out.items()}, on_epoch=True, sync_dist=True)

    def representations(self, x):
        """Per-modality representations the probe reads."""
        if self.variant == "factorcl" and self.probe == "heads":
            e, h = self._embed(self.encoders, x), self.heads
            return [torch.cat([h.infonce_x1x2[i](e[i]), h.club_x1x2[i](e[i]), h[f"infonce_x{i + 1}y"](e[i]),
                               h.infonce_x1x2_cond[i](e[i]), h.club_x1x2_cond[i](e[i])], dim=1)
                    for i in range(2)]
        reps = self._embed(self.encoders, x)
        if self.self_encoders is not None:
            reps = [torch.cat([r, s], dim=1) for r, s in zip(reps, self._embed(self.self_encoders, x))]
        return reps

    def extract_features(self, loader: torch.utils.data.DataLoader, mask_modalities=None, **kwargs):
        """Concatenation of the representations of the modalities kept by `mask_modalities`
        (one mask, or a one-element list of masks as the probe callbacks pass it)."""
        mask = [True, True] if mask_modalities is None else list(mask_modalities)
        if len(mask) == 1:
            mask = list(mask[0])
        X, y = [], []
        for X_, y_ in loader:
            X_ = [x.to(self.device) if isinstance(x, torch.Tensor) else x for x in X_]
            with torch.inference_mode():
                z = torch.cat([r for r, m in zip(self.representations(X_), mask) if m], dim=-1)
            X.extend(z.detach().cpu())
            y.extend(torch.as_tensor(y_).cpu())
        torch.cuda.empty_cache()
        return torch.stack(X, dim=0).to(self.device), torch.stack(y, dim=0).to(self.device)
