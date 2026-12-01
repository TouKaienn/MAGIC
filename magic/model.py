"""Multi-resolution dense feature-grid INR (the MAGIC backbone).

K dense feature grids at geometric resolutions R_0 < R_1 < ... < R_{K-1}; level l
is an `nn.Parameter` of shape [1, F_l, R_l, R_l, R_l].  A query point is
trilinearly sampled on every level, the K feature vectors are concatenated and
decoded by a small ReLU MLP into one scalar.

Each level is a separate tensor so the entropy model can give every level its
own quantisation step and prior, and predict level l from levels < l.
"""
from __future__ import annotations
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as Fn


def parse_int_list(s) -> List[int]:
    if isinstance(s, str):
        return [int(x) for x in s.split(",") if x]
    return [int(x) for x in s]


class _ReLULayer(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.relu = nn.ReLU()
        nn.init.xavier_normal_(self.linear.weight)

    def forward(self, x):
        return self.relu(self.linear(x))


class MultiResFeatureGrid(nn.Module):
    """opt keys: feature_grid_shape ("16,32,64,128,256"), n_features_per_level
    ("16,8,8,4,4"), n_layers, nodes_per_layer, data_min, data_max."""

    def __init__(self, opt: dict):
        super().__init__()
        self.resolutions = parse_int_list(opt["feature_grid_shape"])
        self.K = len(self.resolutions)
        nf = opt.get("n_features_per_level")
        self.n_features_per_level = (parse_int_list(nf) if nf not in (None, "")
                                     else [int(opt["n_features"])] * self.K)
        if len(self.n_features_per_level) != self.K:
            raise ValueError("n_features_per_level and feature_grid_shape must have the same length")

        self.feature_grid_levels = nn.ParameterList([
            nn.Parameter(torch.empty(1, F_l, R, R, R).uniform_(0.0, 1e-2))
            for R, F_l in zip(self.resolutions, self.n_features_per_level)])

        width = int(opt["nodes_per_layer"])
        layers = [_ReLULayer(sum(self.n_features_per_level), width)]
        for _ in range(int(opt["n_layers"]) - 1):
            layers.append(_ReLULayer(width, width))
        layers.append(nn.Linear(width, 1, bias=False))
        self.decoder = nn.Sequential(*layers)

        # output de-normalisation (not stored; rebuilt from metadata)
        self.register_buffer("volume_min", torch.tensor([float(opt["data_min"])]), persistent=False)
        self.register_buffer("volume_max", torch.tensor([float(opt["data_max"])]), persistent=False)

    @property
    def levels(self) -> List[torch.Tensor]:
        return list(self.feature_grid_levels)

    def forward(self, x: torch.Tensor, levels: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """x: [N, 3] in [-1, 1] (volume axis order D, H, W).  `levels` replaces
        the stored grids (quantised grids in training / decoded grids at decode)."""
        grids = self.levels if levels is None else levels
        # Keep the established logical D,H,W query API. Learned grid tensor
        # axes thus correspond to W,H,D; changing this breaks saved decoders.
        coords = x.view(1, 1, 1, x.shape[0], 3)
        feats = [Fn.grid_sample(g, coords, mode="bilinear", align_corners=True)
                 .flatten(0, -2).permute(1, 0) for g in grids]          # each [N, F_l]
        out = self.decoder(torch.cat(feats, dim=1)).float()
        return out * (self.volume_max - self.volume_min) + self.volume_min
