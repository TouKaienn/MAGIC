# Verification of the organized code

Checked locally on 2026-11-30 with Python 3.10.9, PyTorch 2.9.0+cu126,
CUDA 12.6, and an NVIDIA GeForce RTX 4090.

The input archive was `MAGIC_code_20261130.zip`, SHA256
`ecbd01f6ac45625b7a0cd6f30342a5434c5845a7c84527c1586e634bd86f36b5`.
Its H200 comparison logs are source-provided evidence, not runs repeated for
this update. The original archive has been retained separately.

## Automated checks

Run from the repository root after installing the runtime dependencies and pytest:

```bash
python -m pytest -q
```

The local environment also contains an unrelated `torchtyping` pytest plugin
that is incompatible with its installed PyTorch. The verified command disables
external plugin discovery without changing the environment:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

All 39 tests passed in this environment. The tests exercise spatially corresponding context, legacy coordinate handling,
real arithmetic-coding round trips, the sampling warmup and global uniform
fraction, small-volume sampling with replacement, saved float16 precision,
checkpoint validation, non-cubic volume coordinates, bounded reconstruction,
RAW export and evaluation output, and direct renderer queries.

The training, decompression, and rendering `--help` entry points were also run.

## CUDA integration checks

A synthetic non-cubic float32 volume of shape `(8,12,16)` was trained for 12
iterations with small grids `(2,4,8)`, three feature counts `(2,2,1)`, 256 samples
per iteration, and two uniform warmup iterations. This exercised active sampling,
quantization, rate optimization, arithmetic encoding, and loading the saved model.

The saved-precision training PSNR, all-voxel decompression PSNR, and PSNR computed
from the exported RAW file in the original value range agreed within `1e-4` dB.
The same model rendered successfully at `32x32` pixels with 32 samples per ray,
using direct `mlp` queries.

For the bundled historical `example_run`, the old and new loaders were run on
the same local environment. All five decoded feature grids and predictions at
1,024 query coordinates were bit-for-bit identical. This establishes parity
with the previous loader here; it does not establish arbitrary cross-device
arithmetic-decoder portability.

These are functional checks. The full 20,000-iteration, five-seed paper
experiments and operating-point calibration were not rerun during this update.
