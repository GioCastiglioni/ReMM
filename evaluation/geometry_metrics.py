"""Geometry metrics of a multimodal representation, shared by `analysis/geometry.py` (final
checkpoints) and `evaluation/geometry_callback.py` (during training).

`measure` embeds three passes and returns a flat {name: value} dict:
  train / test   the probe's preprocessing, unbiased pairs, labels of the four Trifeatures tasks
  views          two augmented views of the run's own pairs, as in pre-training
Spaces: `fusion` (the fusion module output, read by the probes) and, for regularized models,
`head` (the projector output, on which L_align and L_reg act). Masks: x1 alone, x2 alone, joint.
MM-DINO / MM-BYOL are read through `probe_encoder`, as their probes are.

Per space and mask (test pass):
  erank, pr, d90, top1   spectrum of the centred embeddings
  uniformity             log E exp(-2 ||u_i - u_j||^2) over pairs of l2-normalised embeddings
  sw2_iso                sliced W2^2 between projections and N(0, 1) after centring and one global
                         scale: deviation from an isotropic Gaussian
  sw2_shape              the same with each projection standardised: shape only, isotropy removed
  norm_cv                std / mean of the centred norms: concentration on a shell
Per space, across masks (test pass):
  gap_<m>                || mean u_m - mean u_joint ||, modality gap of each unimodal mask
  cka_<m> / cka_12       linear CKA unimodal-joint / between the unimodal masks
  r2_joint               variance of the joint embedding explained linearly by [x1 alone, x2 alone],
                         fitted on half of the test pairs, scored on the other half
Per space and positive pair of the objective (views pass, l2-normalised):
  align_<pair>           E || u_a - u_b ||^2
  retr_<pair>            top-1 retrieval of the positive among all pairs of the pass
  pos_<pair>             softmax probability of the positive at temperature 0.1
Head halves (joint mask): spectrum of each half and CKA between halves.
Diagnostic probes (`probe/<features>/<task>`): multinomial logistic regression, fixed L2,
class-balanced loss, balanced accuracy, on the fusion output of each mask and on each head half.
They track trends; the reported accuracies come from the paper's probe protocol.
"""
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

TASKS = ("share", "unique1", "unique2", "synergy")
MASKS = ("x1", "x2", "joint")
PAIRS = {"x1-joint": (("x1", 1), ("joint", 2)), "x2-joint": (("x2", 1), ("joint", 2)),
         "joint-joint": (("joint", 1), ("joint", 2))}


@torch.no_grad()
def embed(model, x, device):
    """Fusion and head outputs of the three masks for one input [x1, x2]."""
    x = [t.to(device, non_blocking=True) for t in x]
    masks = [[True, False], [False, True], [True, True]]
    is_mmsd = hasattr(model, "probe_encoder")
    enc = model.probe_encoder if is_mmsd else model.encoder
    fus = enc(x, mask_modalities=masks)
    out = {("fusion", m): z.float().cpu() for m, z in zip(MASKS, fus)}
    if not is_mmsd:
        out.update({("head", m): model.head(z).float().cpu() for m, z in zip(MASKS, fus)})
    return out


def collect(model, batches, device, views=False):
    acc = defaultdict(list)
    for batch in batches:
        if views:
            for v, x in enumerate(batch, start=1):
                for k, z in embed(model, x, device).items():
                    acc[k + (v,)].append(z)
        else:
            x, y = batch
            for k, z in embed(model, x, device).items():
                acc[k].append(z)
            acc["y"].append(y)
    return {k: torch.cat(v) for k, v in acc.items()}


def spectrum(z):
    z = (z - z.mean(0)).double()
    s = torch.linalg.svdvals(z)
    p = (s / s.sum()).clamp_min(1e-12)
    lam = s ** 2
    frac = lam / lam.sum()
    return dict(erank=float(torch.exp(-(p * p.log()).sum())), pr=float(lam.sum() ** 2 / (lam ** 2).sum()),
                d90=int((torch.cumsum(frac, 0) < 0.9).sum()) + 1, top1=float(frac[0]))


def uniformity(z, n=4096, t=2.0):
    u = F.normalize(z[:n].double(), dim=1)
    d2 = torch.cdist(u, u).pow(2)
    off = ~torch.eye(len(u), dtype=torch.bool)
    return float(torch.logsumexp(-t * d2[off], 0) - math.log(off.sum()))


def gaussianity(z, n_dirs=256):
    zc = (z - z.mean(0)).double()
    g = torch.Generator().manual_seed(0)
    w = F.normalize(torch.randn(z.shape[1], n_dirs, generator=g, dtype=torch.float64), dim=0)
    proj = zc @ w
    n = len(zc)
    q = torch.special.ndtri((torch.arange(1, n + 1, dtype=torch.float64) - 0.5) / n)
    # an isotropic Gaussian has the same variance on every direction: one global RMS scale
    iso = (proj / zc.pow(2).mean().sqrt()).sort(0).values
    shape = ((proj - proj.mean(0)) / proj.std(0)).sort(0).values
    norms = zc.norm(dim=1)
    return dict(sw2_iso=float((iso - q[:, None]).pow(2).mean()),
                sw2_shape=float((shape - q[:, None]).pow(2).mean()),
                norm_cv=float(norms.std() / norms.mean()))


def cka(a, b):
    a, b = (a - a.mean(0)).double(), (b - b.mean(0)).double()
    return float((b.T @ a).norm() ** 2 / ((a.T @ a).norm() * (b.T @ b).norm()))


def r2_linear(x, y, ridge=1e-3):
    x, y = x.double(), y.double()
    h = len(x) // 2
    mx, my = x[:h].mean(0), y[:h].mean(0)
    xa, ya = x[:h] - mx, y[:h] - my
    reg = ridge * xa.pow(2).sum() / x.shape[1]
    w = torch.linalg.solve(xa.T @ xa + reg * torch.eye(x.shape[1], dtype=x.dtype), xa.T @ ya)
    pred = (x[h:] - mx) @ w + my
    return float(1 - (y[h:] - pred).pow(2).sum() / (y[h:] - y[h:].mean(0)).pow(2).sum())


def probe(xtr, ytr, xte, yte, device, wd=1e-4, iters=200):
    """Multinomial logistic regression with a class-balanced loss; returns balanced accuracy."""
    mu, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
    xtr, xte = ((xtr - mu) / sd).to(device), ((xte - mu) / sd).to(device)
    ytr, yte = ytr.long().to(device), yte.long().to(device)
    k = int(max(ytr.max(), yte.max())) + 1
    counts = torch.bincount(ytr, minlength=k).float().clamp_min(1)
    weight = counts.sum() / (k * counts)
    lin = torch.nn.Linear(xtr.shape[1], k).to(device)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lin(xtr), ytr, weight=weight) + wd * lin.weight.pow(2).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        pred = lin(xte).argmax(1)
    recalls = [float((pred[yte == c] == c).float().mean()) for c in range(k) if (yte == c).any()]
    return float(np.mean(recalls))


def measure(model, train_batches, test_batches, view_batches, device):
    te = collect(model, test_batches, device)
    rows = {}
    spaces = sorted({k[0] for k in te if k != "y"})
    for s in spaces:
        for m in MASKS:
            z = te[(s, m)]
            rows.update({f"{s}/{m}/{k}": v for k, v in {**spectrum(z), **gaussianity(z)}.items()})
            rows[f"{s}/{m}/uniformity"] = uniformity(z)
        un = {m: F.normalize(te[(s, m)], dim=1) for m in MASKS}
        for m in ("x1", "x2"):
            rows[f"{s}/gap_{m}"] = float((un[m].mean(0) - un["joint"].mean(0)).norm())
            rows[f"{s}/cka_{m}"] = cka(te[(s, m)], te[(s, "joint")])
        rows[f"{s}/cka_12"] = cka(te[(s, "x1")], te[(s, "x2")])
        rows[f"{s}/r2_joint"] = r2_linear(torch.cat([te[(s, "x1")], te[(s, "x2")]], 1), te[(s, "joint")])

    vw = collect(model, view_batches, device, views=True)
    for s in spaces:
        for name, ((ma, va), (mb, vb)) in PAIRS.items():
            a = F.normalize(vw[(s, ma, va)], dim=1).to(device)
            b = F.normalize(vw[(s, mb, vb)], dim=1).to(device)
            sim = a @ b.T
            idx = torch.arange(len(a), device=device)
            rows[f"{s}/align_{name}"] = float((a - b).pow(2).sum(1).mean())
            rows[f"{s}/retr_{name}"] = float((sim.argmax(1) == idx).float().mean())
            rows[f"{s}/pos_{name}"] = float(torch.softmax(sim / 0.1, 1)[idx, idx].mean())

    tr = collect(model, train_batches, device)
    feats = {f"fusion_{m}": (tr[("fusion", m)], te[("fusion", m)]) for m in MASKS}
    if "head" in spaces:
        h_tr, h_te = tr[("head", "joint")], te[("head", "joint")]
        half = h_tr.shape[1] // 2
        feats.update({"head_h1": (h_tr[:, :half], h_te[:, :half]), "head_h2": (h_tr[:, half:], h_te[:, half:])})
        rows["head/cka_halves"] = cka(h_te[:, :half], h_te[:, half:])
        for name, sl in (("h1", slice(0, half)), ("h2", slice(half, None))):
            rows.update({f"head/{name}/{k}": v for k, v in spectrum(h_te[:, sl]).items() if k in ("erank", "pr")})
    for name, (xtr, xte) in feats.items():
        for t, task in enumerate(TASKS):
            rows[f"probe/{name}/{task}"] = probe(xtr, tr["y"][:, t], xte, te["y"][:, t], device)
    return rows
