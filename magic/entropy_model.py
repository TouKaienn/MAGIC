"""Neural entropy model with cross-level context (MAGIC).

Every grid level l has a learned per-channel quantisation step 1/s_l
(s_l = exp(log_scale[l])); the integer symbols are x_int = round(x * s_l).

  * level 0 (anchor):  per-channel prior (mu_0, sigma_0), no context.
  * level l >= 1:      per-node prior (mu, sigma) predicted by a 2-layer MLP from
                       the already-decoded coarser levels (the `context_window`
                       levels just below l), trilinearly sampled at the node.

The symbol probability is p = CDF(x + 1/2) - CDF(x - 1/2) under a Laplace
(default) or Gaussian prior; the rate is -log2 p.  In training the rate of the
context-coded levels is estimated from `sample_num` random nodes per step
(split over levels in proportion to their size).
"""
from __future__ import annotations
import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as Fn


def _ctx_lo(l: int, window) -> int:
    """First context level used for level l (window None = all coarser levels)."""
    return 0 if not window else max(0, l - window)


def _sample_levels_at(grids: List[torch.Tensor], R: int, device,
                      legacy_context_order: bool = False) -> List[torch.Tensor]:
    """Trilinearly sample each [1, F, R_i, R_i, R_i] grid at all nodes of an R^3 grid."""
    v = torch.linspace(-1, 1, R, device=device) if R > 1 else torch.zeros(1, device=device)
    g = torch.stack(torch.meshgrid(v, v, v, indexing="ij"), dim=-1).view(1, R, R, R, 3)
    if not legacy_context_order:
        # Tensor axes are D,H,W; grid_sample takes coordinates W,H,D.
        g = g.flip(-1)
    return [Fn.grid_sample(grid, g, mode="bilinear", align_corners=True) for grid in grids]


def _activation(name: str) -> nn.Module:
    name = (name or "gelu").lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"unknown activation {name!r}")


class _LevelContextMLP(nn.Module):
    """[..., in] -> [..., 2F] (mu, log sigma).  Output layer starts at mu = 0,
    sigma = init_sigma."""

    def __init__(self, in_features: int, out_features: int, hidden: int,
                 init_log_sigma: float, activation: str):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.fc2 = nn.Linear(hidden, 2 * out_features)
        self.act = _activation(activation)
        nn.init.zeros_(self.fc2.weight)
        self.fc2.bias.data[:out_features].zero_()
        self.fc2.bias.data[out_features:].fill_(init_log_sigma)

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(ctx)))


class MultiResLevelContextEntropyModel(nn.Module):

    def __init__(self, resolutions: List[int], n_features: List[int], hidden: int = 16,
                 distribution: str = "laplace", init_scale: float = 64.0,
                 init_sigma: float = 4.0, context_window: int = 2, sample_num: int = 0,
                 context_start_level: int = 1, activation: str = "gelu",
                 likelihood_clamp_min: float = 1e-12,
                 legacy_context_order: bool = False):
        super().__init__()
        assert distribution in ("gaussian", "laplace")
        self.distribution = distribution
        self.likelihood_clamp_min = float(likelihood_clamp_min)
        self.resolutions = [int(r) for r in resolutions]
        self.K = len(self.resolutions)
        self.n_features_per_level = [int(f) for f in n_features]
        assert len(self.n_features_per_level) == self.K
        self.context_window = context_window if context_window and context_window > 0 else None
        self.context_start_level = max(1, int(context_start_level))
        self.legacy_context_order = bool(legacy_context_order)
        F_list = self.n_features_per_level

        # per-level, per-channel quantisation step and anchor prior
        self.log_scale = nn.ParameterList([nn.Parameter(torch.full((F,), math.log(init_scale))) for F in F_list])
        self.anchor_mu = nn.ParameterList([nn.Parameter(torch.zeros(F)) for F in F_list])
        self.anchor_log_sigma = nn.ParameterList([nn.Parameter(torch.full((F,), math.log(init_sigma))) for F in F_list])

        # one context MLP per context-coded level (Identity placeholders keep the indices aligned)
        self.context_mlps = nn.ModuleList()
        for l in range(self.K):
            if l < self.context_start_level:
                self.context_mlps.append(nn.Identity())
            else:
                self.context_mlps.append(_LevelContextMLP(
                    sum(F_list[_ctx_lo(l, self.context_window):l]), F_list[l], hidden,
                    math.log(init_sigma), activation))

        # configuration stored in rest.pt so the decoder can rebuild the model
        self.register_buffer("resolutions_buf", torch.tensor(self.resolutions, dtype=torch.long))
        self.register_buffer("n_features_per_level_buf", torch.tensor(F_list, dtype=torch.long))
        self.register_buffer("context_window_buf", torch.tensor([self.context_window or 0], dtype=torch.long))
        self.register_buffer("context_start_level_buf", torch.tensor([self.context_start_level], dtype=torch.long))
        # bit-stream format flag (always 0 = plain level-wise coding); kept for file-format compatibility
        self.register_buffer("spatial_context_buf", torch.tensor([0], dtype=torch.long))
        # Old checkpoints omit this flag and must keep their original priors.
        self.register_buffer("context_coordinate_order_buf", torch.tensor(
            [0 if self.legacy_context_order else 1], dtype=torch.long))

        # training-time sampled rate: per-level node budget proportional to F_l * R_l^3
        self.sample_num = int(sample_num) if sample_num and sample_num > 0 else 0
        per = [0] * self.K
        if self.sample_num > 0:
            P = [F_list[l] * self.resolutions[l] ** 3 for l in range(self.K)]
            P_tail = sum(P[self.context_start_level:]) or 1
            for l in range(self.context_start_level, self.K):
                per[l] = max(1, min(self.resolutions[l] ** 3, int(round(self.sample_num * P[l] / P_tail))))
        self._sample_num_per_level = per

    # ---- priors ------------------------------------------------------------ #

    def _device(self):
        return self.log_scale[0].device

    def _level_scale(self, l: int) -> torch.Tensor:
        return self.log_scale[l].exp().view(1, -1, 1, 1, 1)

    def _dist(self, mu, sigma):
        if self.distribution == "laplace":
            return torch.distributions.Laplace(mu, sigma)
        return torch.distributions.Normal(mu, sigma)

    def _level_anchor_priors(self, l: int, target_shape):
        F_l = self.n_features_per_level[l]
        mu = self.anchor_mu[l].view(1, F_l, 1, 1, 1).expand(target_shape)
        sigma = self.anchor_log_sigma[l].exp().clamp_min(1e-3).view(1, F_l, 1, 1, 1).expand(target_shape)
        return mu.contiguous(), sigma.contiguous()

    def _level_context_priors(self, l: int, prev_levels: List[torch.Tensor]):
        """(mu, sigma) [1, F_l, R_l, R_l, R_l] for level l from the de-quantised
        coarser levels `prev_levels` (= levels 0..l-1)."""
        ctx = torch.cat(_sample_levels_at(prev_levels[_ctx_lo(l, self.context_window):],
                                          self.resolutions[l], self._device(),
                                          self.legacy_context_order), dim=1)
        out = self.context_mlps[l](ctx.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        F_l = self.n_features_per_level[l]
        return out[:, :F_l].contiguous(), out[:, F_l:].exp().clamp_min(1e-3).contiguous()

    def level_priors(self, l: int, x_int_prev: List[torch.Tensor], shape):
        """Prior of level l (shape [1, F_l, R_l, R_l, R_l]) given the integer
        symbols of levels < l -- exactly what encoder and decoder use."""
        if l < self.context_start_level:
            return self._level_anchor_priors(l, shape)
        return self._level_context_priors(l, [x_int_prev[i] / self._level_scale(i) for i in range(l)])

    def _bits(self, x, mu, sigma):
        d = self._dist(mu, sigma)
        p = (d.cdf(x + 0.5) - d.cdf(x - 0.5)).clamp_min(self.likelihood_clamp_min)
        return -torch.log2(p)

    # ---- quantisation ------------------------------------------------------ #

    def quantize_train_level(self, x_l: torch.Tensor, l: int):
        """Continuous relaxation with uniform noise in one quantization bin."""
        s = self._level_scale(l)
        x_scaled = x_l * s
        x_noisy = x_scaled + torch.empty_like(x_scaled).uniform_(-0.5, 0.5)
        return x_noisy / s, x_noisy

    def quantize_eval_level(self, x_l: torch.Tensor, l: int):
        s = self._level_scale(l)
        x_int = torch.round(x_l * s)
        return x_int / s, x_int

    def quantize_eval_all(self, levels: List[torch.Tensor]):
        q = [self.quantize_eval_level(x, l) for l, x in enumerate(levels)]
        return [a for a, _ in q], [b for _, b in q]

    # ---- rate -------------------------------------------------------------- #

    def rate_bits_all_levels(self, levels_scaled: List[torch.Tensor]):
        """Exact (dense) rate of all levels; `levels_scaled[l]` = x_l * s_l (noisy or integer)."""
        bits = []
        for l in range(self.K):
            x_l = levels_scaled[l]
            if l < self.context_start_level:
                mu, sigma = self._level_anchor_priors(l, x_l.shape)
            else:
                mu, sigma = self._level_context_priors(
                    l, [levels_scaled[i] / self._level_scale(i) for i in range(l)])
            bits.append(self._bits(x_l, mu, sigma).sum())
        return torch.stack(bits).sum(), bits

    def _rate_bits_level_sampled(self, l: int, levels_scaled: List[torch.Tensor]):
        """Unbiased estimate of level l's rate from M random nodes."""
        R, F_l, dev = self.resolutions[l], self.n_features_per_level[l], self._device()
        M = self._sample_num_per_level[l]
        di = torch.randint(0, R, (M,), device=dev)
        hi = torch.randint(0, R, (M,), device=dev)
        wi = torch.randint(0, R, (M,), device=dev)
        vals = levels_scaled[l][0][:, di, hi, wi].t()                       # [M, F_l]
        lin = torch.linspace(-1, 1, R, device=dev) if R > 1 else torch.zeros(1, device=dev)
        grid = torch.stack([lin[di], lin[hi], lin[wi]], dim=-1).view(1, M, 1, 1, 3)
        if not self.legacy_context_order:
            grid = grid.flip(-1)
        ctx = []
        for i in range(_ctx_lo(l, self.context_window), l):
            s = Fn.grid_sample(levels_scaled[i] / self._level_scale(i), grid, mode="bilinear", align_corners=True)
            ctx.append(s.view(self.n_features_per_level[i], M).t())
        out = self.context_mlps[l](torch.cat(ctx, dim=-1))                  # [M, 2F_l]
        mu, sigma = out[:, :F_l], out[:, F_l:].exp().clamp_min(1e-3)
        return self._bits(vals, mu, sigma).sum() * (float(R) ** 3 / M)

    def rate_bits_all_levels_sampled(self, levels_scaled: List[torch.Tensor]):
        bits = []
        for l in range(self.K):
            if l < self.context_start_level:
                x_l = levels_scaled[l]
                mu, sigma = self._level_anchor_priors(l, x_l.shape)
                bits.append(self._bits(x_l, mu, sigma).sum())
            else:
                bits.append(self._rate_bits_level_sampled(l, levels_scaled))
        return torch.stack(bits).sum(), bits

    def quantize_and_rate_all(self, levels: List[torch.Tensor]):
        """Training forward: noisy levels (for the INR) + estimated total rate (bits)."""
        q = [self.quantize_train_level(x, l) for l, x in enumerate(levels)]
        x_q, x_scaled = [a for a, _ in q], [b for _, b in q]
        if self.sample_num > 0:
            rate, per = self.rate_bits_all_levels_sampled(x_scaled)
        else:
            rate, per = self.rate_bits_all_levels(x_scaled)
        return x_q, rate, per
