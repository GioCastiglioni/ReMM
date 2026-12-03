import math
import torch
import torch.nn as nn
import torch.nn.functional as func
import torch.distributed as dist
from utils import all_gather_batch_with_grad

def all_reduce(tensor, op="AVG"):
    if dist.is_available() and dist.is_initialized():
        reduce_op = dist.ReduceOp.MAX if op == "MAX" else dist.ReduceOp.AVG
        dist.all_reduce(tensor, op=reduce_op)
    return tensor

class WrapperLoss(nn.Module):
    """L = L_align + reg_weight * L_reg over the unimodal masks and the joint embedding.

    `reconstruction` picks the alignment criterion and `regularization` the regularizer,
    so one class covers every regularized configuration of the study.
    """
    NEG_SAMPLE_REGS = ('neg-samples', 'sem-aware', 'neg-samples-multi', 'neg-samples-dcl',
                       'neg-samples-dcl-cross', 'neg-samples-cross')
    PER_EMBED_NEG_REGS = ('neg-samples', 'sem-aware', 'neg-samples-dcl',
                          'neg-samples-dcl-cross', 'neg-samples-cross')
    PROTO_ONLY_REGS = ('sigreg-multi', 'visreg-multi')
    PER_MASK_REGS = ('sigreg-permask',)
    # name -> (mode, gaussian regularizer, contrastive regularizer), combined as
    # 0.5 * ((1 - mix_rho) * gaussian + mix_rho * contrastive).
    #   mix  : both act on the whole embedding.
    #   split: the contrastive one sees the first half of the coordinates and the
    #          gaussian one the second half. With the MSE alignment averaging over
    #          coordinates, each half is then its own single-regularizer objective.
    COMPOSITE_REGS = {
        'mix-sigreg-neg-samples': ('mix', 'sigreg', 'neg-samples'),
        'split-sigreg-neg-samples': ('split', 'sigreg', 'neg-samples'),
        'mix-sigreg-neg-samples-cross': ('mix', 'sigreg', 'neg-samples-cross'),
        'split-sigreg-neg-samples-cross': ('split', 'sigreg', 'neg-samples-cross'),
    }
    SEM_AWARE_MARGIN = 0.5

    def __init__(
        self,
        weights=None,
        reconstruction='mse',
        regularization='sigreg',
        temperature=0.1,
        sigma_max=2.0,
        sigma_min=0.5,
        reg_weight=0.05,
        mix_rho=0.95,
        K=4096,
        stop_grad=False,
        vicreg_inv_coeff=25.0,
        vicreg_std_coeff=25.0,
        vicreg_cov_coeff=1.0,
    ):
        super().__init__()
        self.weights = weights
        self.reconstruction = reconstruction
        self.regularization = regularization
        self.temperature = temperature
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.sigma = sigma_max
        self.reg_weight = reg_weight
        self.mix_rho = mix_rho
        if regularization in self.COMPOSITE_REGS:
            if reconstruction == 'cosine':
                raise ValueError(f"{regularization} needs an unnormalized alignment: a gaussian "
                                 "regularizer cannot be satisfied by unit vectors")
            if not 0.0 <= mix_rho <= 1.0:
                raise ValueError(f"mix_rho must lie in [0, 1], got {mix_rho}")
        self.stop_grad = stop_grad
        self.K = K
        self.INF = 1e8

        self.vicreg_std_coeff = vicreg_std_coeff
        self.vicreg_cov_coeff = vicreg_cov_coeff
        self.vicreg_inv_coeff = vicreg_inv_coeff

        self._cached_B = -1
        self._cached_target = None

        gaussian = self.COMPOSITE_REGS[regularization][1] if regularization in self.COMPOSITE_REGS \
            else regularization
        if gaussian in ('sigreg', 'sigreg-multi', 'sigreg-permask'):
            self.sigreg = SlicingUnivariateTest(EppsPulley(n_points=17), num_slices=self.K)

    def step(self, current_epoch, total_epochs):
        if self.reconstruction == 'rbf':
            self.sigma = self.sigma_min + 0.5 * (self.sigma_max - self.sigma_min) * (1 + math.cos(math.pi * current_epoch / total_epochs))

    @torch.no_grad()
    def _alignment_mse(self, z1_all, z2_all, prototype, w_tensor):
        """Raw MSE of each view against the prototype, logged for monitoring only.

        With 'rbf' the loss is a correntropy whose reported value climbs as sigma anneals
        even while the underlying error shrinks, so the logs read the raw error instead.
        """
        vals = []
        for i in range(len(z1_all)):
            m1 = func.mse_loss(z1_all[i], z2_all[prototype], reduction='none').mean()
            m2 = func.mse_loss(z2_all[i], z1_all[prototype], reduction='none').mean()
            vals.append((m1 + m2) / 2.0)
        stacked = torch.stack(vals)
        return torch.mean(stacked * w_tensor) if w_tensor is not None else stacked.mean()

    def calc_similarity(self, x, y):
        x, y = torch.broadcast_tensors(x, y)
        if self.reconstruction == 'mse':
            return func.mse_loss(x, y, reduction='none').mean(dim=-1)
        elif self.reconstruction == 'l1':
            return func.l1_loss(x, y, reduction='none').mean(dim=-1)
        elif self.reconstruction == 'huber':
            return func.huber_loss(x, y, reduction='none').mean(dim=-1)
        elif self.reconstruction == 'rbf':
            mse = func.mse_loss(x, y, reduction='none').mean(dim=-1)
            correntropy = torch.exp(-mse / (2 * self.sigma ** 2))
            return 1.0 - correntropy
        elif self.reconstruction == 'cosine':
            return - (x * y).sum(dim=-1) / self.temperature

        raise ValueError(f"Unknown reconstruction metric: {self.reconstruction}")

    def _neg_samples_matrix(self, x, y, semantic_margin=None, cross_only=False):
        """The [2N, 2N] score matrix whose row-wise logsumexp is the InfoNCE denominator.

        Rows 0..N-1 come from x, rows N..2N-1 from y. Every row holds one positive
        and 2N-2 negatives, and the positive sits exactly on the main diagonal:
        sim_Z[i, i] = sim_xy[i, i] and sim_Z[N+i, N+i] = sim_xy.T[i, i]. The two
        self-similarity diagonals land off-diagonal, at [i, N+i] and [N+i, i], so
        masking eye(2N) removes the positives and nothing else.
        """
        # dim: [N, D]
        N = len(x)

        sim_xx = -self.calc_similarity(x.unsqueeze(1), x.unsqueeze(0))
        sim_yy = -self.calc_similarity(y.unsqueeze(1), y.unsqueeze(0))
        sim_xy = -self.calc_similarity(x.unsqueeze(1), y.unsqueeze(0))

        if semantic_margin is not None:
            with torch.no_grad():
                if self.reconstruction == 'cosine':
                    prior_xx = torch.clamp(sim_xx, min=0.0)
                    prior_yy = torch.clamp(sim_yy, min=0.0)
                    prior_xy = torch.clamp(sim_xy, min=0.0)
                else:
                    prior_xx = sim_xx
                    prior_yy = sim_yy
                    prior_xy = sim_xy

            sim_xx = sim_xx - semantic_margin * prior_xx
            sim_yy = sim_yy - semantic_margin * prior_yy
            sim_xy = sim_xy - semantic_margin * prior_xy

        # `cross_only` drops the whole same-set blocks rather than just their
        # diagonals: rows of x are then scored against y alone. What remains is the
        # cross term, which is where a cross-modal conjunction can live at all --
        # repelling z_x,i from z_x,j is instance discrimination within one set and
        # carries no information about the pairing.
        eye = torch.eye(N, device=x.device)
        sim_xx = sim_xx - self.INF * (torch.ones_like(eye) if cross_only else eye)
        sim_yy = sim_yy - self.INF * (torch.ones_like(eye) if cross_only else eye)

        # Matrix shape: [2N, 2N]
        sim_Z1 = torch.cat([sim_xy, sim_xx], dim=1)
        sim_Z2 = torch.cat([sim_yy, sim_xy.T], dim=1)
        return torch.cat([sim_Z1, sim_Z2], dim=0)

    def _neg_samples_reduce(self, sim_Z, drop_pos):
        if drop_pos:
            sim_Z = sim_Z - self.INF * torch.eye(sim_Z.shape[0], device=sim_Z.device)
        return torch.logsumexp(sim_Z, dim=1).mean()

    def _neg_samples_pair(self, x, y, semantic_margin=None, drop_pos=False,
                          cross_only=False):
        return self._neg_samples_reduce(self._neg_samples_matrix(x, y, semantic_margin, cross_only),
                                        drop_pos)

    def _composite_reg(self, z1_all, z2_all, prototype, w_tensor):
        """A regularizer of COMPOSITE_REGS."""
        mode, gaussian, contrastive = self.COMPOSITE_REGS[self.regularization]
        D = z1_all[0].shape[-1]
        if mode == 'split':
            c_dims, g_dims = slice(0, D // 2), slice(D // 2, D)
        else:
            c_dims = g_dims = slice(None)

        def reduce(vals):
            vals = torch.stack(vals)
            return torch.mean(vals * w_tensor) if w_tensor is not None else vals.mean()

        drop_pos = contrastive in ('neg-samples-dcl', 'neg-samples-dcl-cross')
        cross = contrastive in ('neg-samples-cross', 'neg-samples-dcl-cross')
        regs = []
        for i in range(len(z1_all)):
            tgt1 = z2_all[prototype].detach() if self.stop_grad else z2_all[prototype]
            tgt2 = z1_all[prototype].detach() if self.stop_grad else z1_all[prototype]
            reg1 = self._neg_samples_pair(z1_all[i][..., c_dims], tgt1[..., c_dims],
                                          None, drop_pos, cross)
            reg2 = self._neg_samples_pair(z2_all[i][..., c_dims], tgt2[..., c_dims],
                                          None, drop_pos, cross)
            regs.append((reg1 + reg2) / 2.0)
        reg_c = reduce(regs)

        if gaussian == 'sigreg':
            reg_g = self.sigreg(torch.cat(list(z1_all) + list(z2_all), dim=0)[..., g_dims])
        elif gaussian == 'sigreg-permask':
            reg_g = reduce([self.sigreg(torch.cat([z1_all[i], z2_all[i]], dim=0)[..., g_dims])
                            for i in range(len(z1_all))])
        else:
            raise ValueError(f"Unsupported gaussian part {gaussian!r} in {self.regularization}")

        rho = self.mix_rho
        return 0.5 * ((1 - rho) * reg_g + rho * reg_c)

    def off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def forward_vicreg(self, z: torch.Tensor) -> torch.Tensor:
        # dim: [N, D]
        N, D = z.shape
        z = z - z.mean(dim=0)

        std_z = torch.sqrt(z.var(dim=0) + 1e-04)
        std_loss = torch.mean(func.relu(1.0 - std_z))

        cov_z = (z.T @ z) / (N - 1)
        cov_loss = self.off_diagonal(cov_z).pow_(2).sum().div(D)

        return (self.vicreg_std_coeff * std_loss) + (self.vicreg_cov_coeff * cov_loss)

    def forward_visreg(self, z: torch.Tensor) -> torch.Tensor:
        # dim: [M, B, D]
        _, B, D = z.shape
        mu = z.mean(dim=1, keepdim=True)
        center_loss = mu.pow(2).mean()

        z_centered = z - mu
        std = z_centered.norm(dim=1).div(math.sqrt(B)).clamp_min(1e-6)
        scale_loss = (std - 1.0).pow(2).mean()

        z_norm = z_centered / std.detach().unsqueeze(1)
        W = func.normalize(torch.randn(D, self.K, device=z.device, dtype=z.dtype), dim=0)
        p_sorted = (z_norm @ W).sort(dim=1).values
        target = self._get_target(B, z.device).view(1, B, 1)
        shape_loss = (p_sorted - target).pow(2).mean()

        return 0.9 * scale_loss + 1.2 * shape_loss + 0.9 * center_loss

    def _get_target(self, B: int, device) -> torch.Tensor:
        if self._cached_B != B:
            q = torch.linspace(1, B, B, device=device, dtype=torch.float32) / (B + 1)
            self._cached_target = torch.erfinv(2 * q - 1).mul_(math.sqrt(2))
            self._cached_B = B
        return self._cached_target.to(device=device)

    def forward(self, outputs):
        z1, z2, prototype = outputs["aug1_embed"], outputs["aug2_embed"], outputs["prototype"]
        assert len(z1) == len(z2)
        n_emb = len(z1)

        if self.reconstruction == 'cosine':
            z1 = [func.normalize(z, p=2, dim=-1) for z in z1]
            z2 = [func.normalize(z, p=2, dim=-1) for z in z2]

        Z = all_gather_batch_with_grad(z1 + z2)
        z1_all, z2_all = Z[:n_emb], Z[n_emb:]

        loss_sim = []
        loss_reg_local = []

        for i in range(n_emb):
            tgt1 = z2_all[prototype].detach() if self.stop_grad else z2_all[prototype]
            tgt2 = z1_all[prototype].detach() if self.stop_grad else z1_all[prototype]

            sim1 = self.calc_similarity(z1_all[i], tgt1).mean()
            sim2 = self.calc_similarity(z2_all[i], tgt2).mean()
            loss_sim.append((sim1 + sim2) / 2.0)

            if self.regularization in self.PER_EMBED_NEG_REGS:
                margin = self.SEM_AWARE_MARGIN if self.regularization == 'sem-aware' else None
                drop_pos = self.regularization in ('neg-samples-dcl', 'neg-samples-dcl-cross')
                cross = self.regularization in ('neg-samples-dcl-cross',
                                                'neg-samples-cross')
                reg1 = self._neg_samples_pair(z1_all[i], tgt1, margin, drop_pos, cross)
                reg2 = self._neg_samples_pair(z2_all[i], tgt2, margin, drop_pos, cross)
                loss_reg_local.append((reg1 + reg2) / 2.0)

        losses_dict = {"sim_loss_%i"%i: l for i, l in enumerate(loss_sim)}
        w_tensor = torch.tensor(self.weights, device=z1_all[0].device) if self.weights is not None else None

        if w_tensor is not None:
            total_sim_loss = torch.mean(torch.stack(loss_sim) * w_tensor)
        else:
            total_sim_loss = torch.mean(torch.stack(loss_sim))

        total_sim_loss = (self.vicreg_inv_coeff if self.regularization == 'vicreg' else 1.0) * total_sim_loss

        align_mse = self._alignment_mse(z1_all, z2_all, prototype, w_tensor)

        if self.regularization == 'visreg':
            loss_reg = 0.5 * (self.forward_visreg(torch.stack(z1_all, dim=0)) + self.forward_visreg(torch.stack(z2_all, dim=0)))
        elif self.regularization == 'vicreg':
            z1_global = torch.cat(z1_all, dim=0)
            z2_global = torch.cat(z2_all, dim=0)
            loss_reg = 0.5 * (self.forward_vicreg(z1_global) + self.forward_vicreg(z2_global))
        elif self.regularization == 'sigreg':
            z_all_global = torch.cat(Z, dim=0)
            loss_reg = self.sigreg(z_all_global)
        elif self.regularization == 'sigreg-permask':
            # Each mask must look isotropic on its own; the union looking right is
            # not enough. Views are pooled within a mask so the test keeps 2N samples.
            per_mask = torch.stack([
                self.sigreg(torch.cat([z1_all[i], z2_all[i]], dim=0)) for i in range(n_emb)])
            loss_reg = (torch.mean(per_mask * w_tensor) if w_tensor is not None
                        else per_mask.mean())
        elif self.regularization == 'sigreg-multi':
            # Only the joint embedding is asked to be Gaussian; the unimodal masks
            # keep their alignment term and receive no distributional constraint.
            loss_reg = self.sigreg(torch.cat([z1_all[prototype], z2_all[prototype]], dim=0))
        elif self.regularization == 'visreg-multi':
            loss_reg = 0.5 * (self.forward_visreg(z1_all[prototype].unsqueeze(0))
                              + self.forward_visreg(z2_all[prototype].unsqueeze(0)))
        elif self.regularization in self.COMPOSITE_REGS:
            loss_reg = self._composite_reg(z1_all, z2_all, prototype, w_tensor)
        elif self.regularization in self.PER_EMBED_NEG_REGS:
            if w_tensor is not None:
                loss_reg = torch.mean(torch.stack(loss_reg_local) * w_tensor)
            else:
                loss_reg = torch.mean(torch.stack(loss_reg_local))
        elif self.regularization == 'neg-samples-multi':
            tgt1 = z2_all[prototype].detach() if self.stop_grad else z2_all[prototype]
            tgt2 = z1_all[prototype].detach() if self.stop_grad else z1_all[prototype]
            reg1 = self._neg_samples_pair(z1_all[prototype], tgt1)
            reg2 = self._neg_samples_pair(z2_all[prototype], tgt2)
            loss_reg = (reg1 + reg2) / 2.0
        else:
            loss_reg = torch.tensor(0.0, device=z1_all[0].device)

        total_loss = total_sim_loss + self.reg_weight * loss_reg

        return {"loss": total_loss, "loss_sim": total_sim_loss, "loss_reg": loss_reg,
                "align_mse": align_mse, **losses_dict}

class SlicingUnivariateTest(torch.nn.Module):
    def __init__(
        self,
        univariate_test,
        num_slices: int,
        reduction: str = "mean",
        sampler: str = "gaussian",
        clip_value: float = None,
    ):
        super().__init__()
        self.reduction = reduction
        self.num_slices = num_slices
        self.sampler = sampler
        self.univariate_test = univariate_test
        self.clip_value = clip_value
        self.register_buffer("global_step", torch.zeros((), dtype=torch.long))

        self._generator = None
        self._generator_device = None

    def _get_generator(self, device, seed):
        if self._generator is None or self._generator_device != device:
            self._generator = torch.Generator(device=device)
            self._generator_device = device
        self._generator.manual_seed(seed)
        return self._generator

    def forward(self, x):
        with torch.no_grad():
            global_step_sync = all_reduce(self.global_step.clone(), op="MAX")
            seed = global_step_sync.item()
            dev = dict(device=x.device)

            g = self._get_generator(x.device, seed)

            proj_shape = (x.size(-1), self.num_slices)
            A = torch.randn(proj_shape, **dev, generator=g)
            A /= A.norm(p=2, dim=0)
            self.global_step.add_(1)

        stats = self.univariate_test(x @ A)
        if self.clip_value is not None:
            stats[stats < self.clip_value] = 0

        if self.reduction == "mean":
            return stats.mean()
        elif self.reduction == "sum":
            return stats.sum()
        elif self.reduction is None:
            return stats

class UnivariateTest(torch.nn.Module):
    def __init__(self, eps: float = 1e-5, sorted: bool = False):
        super().__init__()
        self.eps = eps
        self.sorted = sorted
        self.g = torch.distributions.normal.Normal(0, 1)

    def prepare_data(self, x):
        if self.sorted:
            s = x
        else:
            s = x.sort(descending=False, dim=-2)[0]
        return s

    def dist_mean(self, x):
        return all_reduce(x, op="AVG")

    @property
    def world_size(self):
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return 1

class EppsPulley(UnivariateTest):
    def __init__(
        self, t_max: float = 5, n_points: int = 17, integration: str = "trapezoid"
    ):
        super().__init__()
        assert n_points % 2 == 1
        self.integration = integration
        self.n_points = n_points

        t = torch.linspace(0, t_max, n_points, dtype=torch.float32)
        self.register_buffer("t", t)
        dt = t_max / (n_points - 1)
        weights = torch.full((n_points,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        self.register_buffer("phi", self.t.square().mul_(0.5).neg_().exp_())
        self.register_buffer("weights", weights * self.phi)

    def forward(self, x):
        N = x.size(-2)
        # dim: (*, N, K, n_points)
        x_t = x.unsqueeze(-1) * self.t
        cos_vals = torch.cos(x_t)
        sin_vals = torch.sin(x_t)

        # dim: (*, n_points)
        cos_mean = cos_vals.mean(-3)
        sin_mean = sin_vals.mean(-3)

        cos_mean = all_reduce(cos_mean, op="AVG")
        sin_mean = all_reduce(sin_mean, op="AVG")

        err = (cos_mean - self.phi).square() + sin_mean.square()

        return (err @ self.weights) * N * self.world_size
