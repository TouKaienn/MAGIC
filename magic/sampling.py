"""Active coordinate sampling (MAGIC).

Each iteration draws `points_per_iteration` voxels.  Modes:

  none           uniform random voxels                        ("random sampling")
  error          random_portion uniform + the rest = top-|residual| voxels of a
                 uniform candidate pool                        ("w/o block entropy")
  entropy        all voxels from the block-entropy prior      ("w/o residual signal", KD-INR style)
  entropy_error  random_portion globally uniform + the rest = top-|residual|
                 voxels of a candidate pool that is itself drawn from the prior  (MAGIC)

Block-entropy prior: the volume is cut into non-overlapping kd_block_size^3 blocks; the
Shannon entropy of each block's value histogram (kd_n_bins bins, block min-max range)
gives a block probability (plus a small floor kd_epsilon); a block is drawn from this
distribution and a voxel uniformly inside it.

Paper defaults: the first 1,000 steps are uniform. Afterwards 90% of the batch
is the top-residual quarter of a candidate pool drawn from the fixed block prior;
the other 10% is globally uniform. Sampling is with replacement.

Optional legacy schedule: the block distribution is (1 - s) * uniform + s * entropy prior with
s(t) = sigmoid(k * (t - 1/2)), t = it / iterations, k = adaptive_schedule_k;
k <= 0 means s = 1 from the start.

Optional (`error_rate_blend_alpha` > 0): the top-residual selection ranks candidates by
residual / rate^alpha, rate = |x_int| of the finest-level cell containing the voxel
(both mean-normalised), i.e. it prefers voxels that are badly reconstructed but cheap.
"""
from __future__ import annotations
import math

import numpy as np
import torch

MODES = ("none", "error", "entropy", "entropy_error")
ALIASES = {"random": "none", "error_sampling": "error", "nint": "error",
           "entropy_block": "entropy", "kd_entropy": "entropy", "kd_nint": "entropy_error"}


def flat_indices_to_coords(idx: torch.Tensor, shape, device) -> torch.Tensor:
    """Row-major voxel indices -> grid_sample coordinates in [-1, 1] (axis order D, H, W)."""
    rem = idx.long()
    unravel = []
    for s in reversed(shape):
        unravel.append(rem % int(s))
        rem = torch.div(rem, int(s), rounding_mode="floor")
    coords = []
    for pos, s in zip(reversed(unravel), shape):
        coords.append(torch.zeros_like(pos, dtype=torch.float32) if int(s) == 1
                      else pos.to(torch.float32) * (2.0 / (int(s) - 1)) - 1.0)
    return torch.stack(coords, dim=-1).to(device)


def schedule_weight(it: int, total_iters: int, k: float) -> float:
    if total_iters <= 0 or k <= 0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-k * (it / total_iters - 0.5)))


def _divisors(n: int):
    out, i = set(), 1
    while i * i <= n:
        if n % i == 0:
            out.update((i, n // i))
        i += 1
    return out


def auto_block_size(shape, target_n_blocks: int = 1_000_000, min_b: int = 2):
    """Per-axis block edge: the divisor of each axis closest to cbrt(N_voxels / target)."""
    target = (float(np.prod(shape)) / max(1, target_n_blocks)) ** (1.0 / 3.0)

    def pick(a):
        cs = [d for d in _divisors(int(a)) if d >= min_b]
        return min(cs, key=lambda b: abs(b - target)) if cs else min_b
    return tuple(pick(a) for a in shape)


@torch.no_grad()
def block_entropy(gt_flat: torch.Tensor, shape, block, n_bins: int = 16):
    """Shannon entropy of every non-overlapping block (KD-INR, Han et al. TVCG 2024)."""
    D, H, W = (int(s) for s in shape)
    bd, bh, bw = block
    assert D % bd == 0 and H % bh == 0 and W % bw == 0, f"block {block} must divide {shape}"
    Bd, Bh, Bw = D // bd, H // bh, W // bw
    blocks = (gt_flat.view(D, H, W).view(Bd, bd, Bh, bh, Bw, bw)
              .permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, bd * bh * bw))
    N, V = blocks.shape
    ent = torch.empty(N, device=blocks.device)
    step = max(1, 32_000_000 // V)
    for i in range(0, N, step):
        b = blocks[i:i + step]
        vmin, vmax = b.min(1, keepdim=True).values, b.max(1, keepdim=True).values
        bins = ((b - vmin) / (vmax - vmin).clamp_min(1e-12) * n_bins).clamp(0, n_bins - 1).long()
        hist = torch.zeros(b.shape[0], n_bins, device=b.device).scatter_add_(1, bins, torch.ones_like(b))
        p = hist / hist.sum(1, keepdim=True).clamp_min(1)
        e = -(p * torch.where(p > 0, p.log(), torch.zeros_like(p))).sum(1)
        ent[i:i + step] = torch.where((vmax - vmin).squeeze(-1) < 1e-12, torch.zeros_like(e), e)
    return ent, (Bd, Bh, Bw)


class ActiveVoxelSampler:

    def __init__(self, full_shape, gt_volume: torch.Tensor, args):
        self.shape = tuple(int(s) for s in full_shape)
        self.n_voxels = int(np.prod(self.shape))
        self.flat_gt = gt_volume.view(-1)
        self.device = gt_volume.device
        self.args = args
        self.mode = ALIASES.get(args.active_sampling, args.active_sampling)
        assert self.mode in MODES, f"unknown active_sampling {args.active_sampling!r}"
        if self.mode in ("entropy", "entropy_error"):
            self._init_entropy_prior()

    def _init_entropy_prior(self):
        a = self.args
        b = int(a.kd_block_size)
        block = auto_block_size(self.shape, int(a.kd_target_n_blocks)) if b <= 0 else (b, b, b)
        E, dims = block_entropy(self.flat_gt, self.shape, block, int(a.kd_n_bins))
        self.block_dims, self.block_edges = dims, block
        prob = E / E.sum().clamp_min(1e-12) + float(a.kd_epsilon) / E.numel()
        prob = prob / prob.sum()
        cdf = torch.cumsum(prob, 0)
        cdf[-1] = 1.0
        self.block_cdf = cdf
        print(f"[sampling] {E.numel()} blocks of {block[0]}x{block[1]}x{block[2]}  "
              f"E_max={E.max().item():.3f}  E_mean={E.mean().item():.3f}  "
              f"constant={(E == 0).float().mean().item():.3f}")

    # ---- primitives ------------------------------------------------------- #

    def _uniform(self, n):
        return torch.randint(0, self.n_voxels, (n,), device=self.device)

    def _from_prior(self, n: int, it: int):
        """n voxels: block from (1-s)*uniform + s*entropy prior, voxel uniform in the block."""
        Bd, Bh, Bw = self.block_dims
        ed, eh, ew = self.block_edges
        D, H, W = self.shape
        nb = self.block_cdf.numel()
        s = schedule_weight(it, int(self.args.iterations), float(self.args.adaptive_schedule_k))
        n_adapt = int(round(n * s))
        parts = []
        if n_adapt > 0:
            parts.append(torch.searchsorted(self.block_cdf, torch.rand(n_adapt, device=self.device)).clamp_max(nb - 1))
        if n - n_adapt > 0:
            parts.append(torch.randint(0, nb, (n - n_adapt,), device=self.device))
        blk = parts[0] if len(parts) == 1 else torch.cat(parts)
        bz, by, bx = blk % Bw, (blk // Bw) % Bh, blk // (Bw * Bh)
        x = bx * ed + torch.randint(0, ed, (n,), device=self.device)
        y = by * eh + torch.randint(0, eh, (n,), device=self.device)
        z = bz * ew + torch.randint(0, ew, (n,), device=self.device)
        return x * (H * W) + y * W + z

    @torch.no_grad()
    def _finest_rate_proxy(self, model, entropy_model):
        """|x_int| of the finest level summed over channels, [R, R, R]."""
        l = len(model.feature_grid_levels) - 1
        x = model.feature_grid_levels[l]
        return (x * entropy_model._level_scale(l)).round().abs().sum(1).squeeze(0)

    def _top_residual(self, pool_idx, n, model, entropy_model):
        with torch.no_grad():
            pred = model(flat_indices_to_coords(pool_idx, self.shape, self.device))
            res = (pred - self.flat_gt[pool_idx].unsqueeze(-1)).abs().squeeze(-1)
        alpha = float(self.args.error_rate_blend_alpha)
        if alpha <= 0:
            return pool_idx[torch.topk(res, n).indices]
        proxy = self._finest_rate_proxy(model, entropy_model)
        R = proxy.shape[0]
        D, H, W = self.shape
        z, y, x = pool_idx % W, (pool_idx // W) % H, pool_idx // (W * H)
        rate = proxy[((x * R) // D).clamp_max(R - 1), ((y * R) // H).clamp_max(R - 1), ((z * R) // W).clamp_max(R - 1)]
        score = (res / res.mean().clamp_min(1e-8)) / (rate / rate.mean().clamp_min(1e-8)).clamp_min(1e-6).pow(alpha)
        return pool_idx[torch.topk(score, n).indices]

    # ---- per-iteration batch ---------------------------------------------- #

    def sample(self, it: int, model, entropy_model) -> torch.Tensor:
        batch = int(self.args.points_per_iteration)
        if self.mode == "none" or it < int(self.args.active_warmup_iterations):
            return self._uniform(batch)
        if self.mode == "entropy":
            return self._from_prior(batch, it)
        n_rnd = int(batch * float(self.args.random_portion))
        n_res = batch - n_rnd
        draw = self._uniform if self.mode == "error" else (lambda n: self._from_prior(n, it))
        parts = []
        if n_res > 0:
            mult = max(1.0, float(self.args.active_candidate_multiplier))
            # Draws are with replacement: a small volume can still supply a full
            # candidate batch. Capping by volume size can leave fewer than n_res.
            pool = draw(max(n_res, int(round(n_res * mult))))
            parts.append(self._top_residual(pool, n_res, model, entropy_model))
        if n_rnd > 0:
            parts.append(self._uniform(n_rnd))
        return torch.cat(parts)
