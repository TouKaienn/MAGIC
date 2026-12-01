"""Shared loading and bounded-memory reconstruction for MAGIC checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn

from .ac_codec import decode_multires_level_ac
from .entropy_model import MultiResLevelContextEntropyModel
from .model import MultiResFeatureGrid
from .sampling import flat_indices_to_coords


@dataclass
class LoadedCheckpoint:
    metadata: dict
    model: MultiResFeatureGrid
    levels: list[torch.Tensor]
    feature_path: Path


def _validate_state(message, *, missing_prefix=None, allowed_missing=()):
    missing = [key for key in message.missing_keys
               if key not in allowed_missing
               and not (missing_prefix and key.startswith(missing_prefix))]
    if missing or message.unexpected_keys:
        raise RuntimeError(f"Checkpoint state mismatch: missing={missing}, "
                           f"unexpected={message.unexpected_keys}")


def build_entropy_model(args: dict, em_state: dict, device):
    """Recover the entropy network, including old checkpoints' implicit defaults."""
    required = {"resolutions_buf", "n_features_per_level_buf", "context_window_buf",
                "context_start_level_buf", "spatial_context_buf"}
    missing = sorted(required.difference(em_state))
    if missing:
        raise RuntimeError(f"Checkpoint entropy configuration is missing: {missing}")
    if int(em_state["spatial_context_buf"].item()) != 0:
        raise NotImplementedError("Bitstreams with intra-level spatial context are not supported")
    order = int(em_state["context_coordinate_order_buf"].item()) if "context_coordinate_order_buf" in em_state else 0
    if order not in (0, 1):
        raise ValueError(f"Unsupported context coordinate order: {order}")
    hidden = next((value.shape[0] for key, value in em_state.items()
                   if key.startswith("context_mlps.") and key.endswith(".fc1.weight")),
                  int(args.get("multires_context_hidden", 16)))
    em = MultiResLevelContextEntropyModel(
        resolutions=em_state["resolutions_buf"].tolist(),
        n_features=em_state["n_features_per_level_buf"].tolist(), hidden=hidden,
        distribution=args.get("ac_distribution", "laplace"),
        init_scale=args.get("init_scale", 64.0), init_sigma=args.get("init_sigma", 4.0),
        context_window=int(em_state["context_window_buf"].item()),
        context_start_level=int(em_state["context_start_level_buf"].item()),
        activation=args.get("context_activation", "gelu"),
        legacy_context_order=(order == 0))
    _validate_state(em.load_state_dict(em_state, strict=False),
                    allowed_missing=("context_coordinate_order_buf",))
    # Leave the entropy parameters trainable through arithmetic decoding: the
    # encoder and decoder must select the same floating-point matrix kernels.
    return em.to(device)


def load_checkpoint(save_dir, device="cuda:0") -> LoadedCheckpoint:
    """Read either entropy-coded grids or the no-entropy fp16 ablation output."""
    directory = Path(save_dir)
    metadata = json.loads((directory / "metadata.json").read_text())
    args, opt = metadata["args"], metadata["opt"]
    if int(opt.get("num_positional_encoding_terms", 0)) != 0:
        raise NotImplementedError("Checkpoints with positional encoding are not supported")
    if int(opt.get("n_outputs", 1)) != 1:
        raise NotImplementedError("Only scalar-volume checkpoints are supported")
    rest_path = directory / "rest.pt"
    if not rest_path.exists() and list(directory.glob("rest_l*.pt")):
        raise NotImplementedError("Legacy per-lambda rest files are unsupported; use a unified rest.pt")
    rest = torch.load(rest_path, map_location="cpu", weights_only=True)
    em_state = {key[4:]: value for key, value in rest.items() if key.startswith("_em.")}
    decoder_state = {key: value.float() if value.dtype == torch.float16 else value
                     for key, value in rest.items() if not key.startswith("_em.")}
    model = MultiResFeatureGrid(opt)
    _validate_state(model.load_state_dict(decoder_state, strict=False),
                    missing_prefix="feature_grid_levels.")
    expected_shapes = [(1, channels, resolution, resolution, resolution)
                       for resolution, channels in zip(model.resolutions, model.n_features_per_level)]
    # Discard randomly initialized grids before decoding, so only the restored
    # grids occupy device memory. They will become the model's canonical grids.
    model.feature_grid_levels = nn.ParameterList()
    if args.get("no_entropy_model", False):
        feature_path = directory / "features_fp16.pt"
        saved = torch.load(feature_path, map_location="cpu", weights_only=True)
        levels = [level.detach().float().to(device) for level in saved["fg_levels"]]
    else:
        feature_path = directory / "features.b"
        em = build_entropy_model(args, em_state, device)
        entropy_shapes = [(1, channels, resolution, resolution, resolution)
                          for resolution, channels in zip(em.resolutions, em.n_features_per_level)]
        if entropy_shapes != expected_shapes:
            raise ValueError("Entropy-grid configuration does not match metadata")
        with torch.enable_grad():
            symbols = decode_multires_level_ac(str(feature_path), em)
        with torch.no_grad():
            levels = [value / em._level_scale(level) for level, value in enumerate(symbols)]
    if [tuple(level.shape) for level in levels] != expected_shapes:
        raise ValueError("Saved feature-grid shapes do not match metadata")
    model.feature_grid_levels = nn.ParameterList([nn.Parameter(level.detach(), requires_grad=False)
                                                 for level in levels])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return LoadedCheckpoint(metadata, model, model.levels, feature_path)


def iter_reconstruction(model, levels, shape, device, batch=2 ** 18):
    """Yield (flat start index, [N,1] predictions), materializing only N coordinates."""
    if batch <= 0:
        raise ValueError("batch must be positive")
    count = math.prod(shape)
    for start in range(0, count, batch):
        with torch.no_grad():
            indices = torch.arange(start, min(start + batch, count), device=device)
            coords = flat_indices_to_coords(indices, shape, device)
            values = model(coords, levels=levels).detach()
        yield start, values


def reconstruct_volume(model, levels, shape, device, batch=2 ** 18):
    """Reconstruct [1,1,D,H,W] without a full-volume coordinate tensor."""
    if batch <= 0:
        raise ValueError("batch must be positive")
    volume = torch.empty(math.prod(shape), 1, device=device)
    for start, values in iter_reconstruction(model, levels, shape, device, batch):
        volume[start:start + values.shape[0]] = values
    return volume.view(1, 1, *shape)
