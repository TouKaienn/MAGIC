"""Volume I/O (NetCDF / RAW) and coordinate grids."""
from __future__ import annotations
from pathlib import Path

import numpy as np
import torch


def load_volume(path: str, return_range: bool = False):
    """Load a 3D volume from .nc or .raw.

    .nc  -> uses the first variable from a netCDF4 file.
    .raw -> little-endian float32, X fastest, with `XxYxZ` in the filename.

    Returns: (tensor of shape [1, 1, D, H, W] scaled to [-1, 1], (D, H, W)[, (raw_min, raw_max)]).
    """
    p = Path(path)
    if p.suffix == ".nc":
        import netCDF4 as nc
        with nc.Dataset(str(p)) as f:
            v = next(iter(f.variables))
            arr = np.array(f[v]).astype(np.float32)
    elif p.suffix == ".raw":
        # parse "<name>_XxYxZ_float32.raw" (filename lists dims as x,y,z)
        parts = p.stem.split("_")
        dims = None
        for tok in parts:
            if "x" in tok and all(s.isdigit() for s in tok.split("x")):
                dims = tuple(int(s) for s in tok.split("x"))
                break
        if dims is None or len(dims) != 3 or any(s < 1 for s in dims):
            raise ValueError(f"Cannot infer shape from {p.name}; "
                              "filename must contain three positive dimensions XxYxZ")
        # Raw scalar volumes are stored z,y,x (x fastest-varying), while the
        # filename lists x,y,z. Reshape with reversed dims so the array axes
        # match the physical (z,y,x) layout. No-op for cubic volumes; required
        # for non-cubic ones (else geometry is scrambled -> PSNR collapses).
        dims = tuple(reversed(dims))
        arr = np.fromfile(p, dtype='<f4').astype(np.float32, copy=False).reshape(dims)
    else:
        raise ValueError(f"Unsupported file type: {p}")
    if arr.ndim != 3 or any(s < 1 for s in arr.shape):
        raise ValueError(f"Expected a nonempty 3D scalar volume, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Volume contains non-finite scalar values")
    # Normalize to [-1, 1] for well-conditioned optimization (matches NeurComp's
    # internal scaling). Linear & monotonic -> PSNR is invariant to it, so it
    # only improves convergence (critical for e.g. chameleon, raw range 0..65534).
    # No-op for volumes already in [-1, 1]. Both train.py and decompress.py call
    # this, so GT is consistent end-to-end.
    a_min, a_max = float(arr.min()), float(arr.max())
    if a_max > a_min:
        arr = (2.0 * (arr - a_min) / (a_max - a_min) - 1.0).astype(np.float32)
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)               # [1,1,D,H,W]
    if return_range:
        return t, arr.shape, (a_min, a_max)
    return t, arr.shape


def make_coord_grid(shape: tuple[int, ...], device,
                     align_corners: bool = True) -> torch.Tensor:
    """Generate all logical (D,H,W) query coordinates in [-1,1]^3.

    Use flat_indices_to_coords for batched queries of large volumes. These
    logical coordinates are the model's API, not grid_sample's (W,H,D) order.
    """
    if align_corners:
        ranges = [torch.linspace(-1, 1, s, device=device) if s > 1
                  else torch.zeros(1, device=device) for s in shape]
    else:
        ranges = [torch.linspace(-1 + 1.0 / s, 1 - 1.0 / s, s, device=device)
                  for s in shape]
    grids = torch.meshgrid(*ranges, indexing="ij")
    coords = torch.stack(grids, dim=-1).reshape(-1, len(shape))
    return coords                                                     # [N, ndim]
