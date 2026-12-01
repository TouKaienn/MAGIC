# Reproducibility and release scope

This release combines the compact MAGIC implementation supplied on 2026-11-30 with the existing volume renderer and magnetic example. New training uses the paper's stated defaults and a corrected, versioned entropy-context coordinate convention. The changes affect optimization and probability prediction. The source rate weights are consequently **starting points, not calibrated reproductions of the published table entries**. No paper measurements are replaced by the results of these changes.

## Training protocol

All datasets use grid resolutions `(16,32,64,128,256)` and channels `(16,8,8,4,4)`: 77,922,304 grid parameters. The decoder has two hidden layers of width 64 with ReLU; the cross-level context MLPs have hidden width 16 with GELU. The finest two available coarser levels supply context. Level 0 uses a factorized Laplace prior; finer levels predict per-node Laplace distributions. Quantization steps are learned per channel, with additive uniform noise during training and actual rounding for coding.

| Setting | Value |
| --- | --- |
| Optimizer | Adam, betas `(0.9,0.99)`, epsilon `1e-15` |
| Iterations / batch | `20000` / `65536` voxels |
| Learning rate | Cosine from `0.01` to `0.00001` |
| Warmup | First `1000` iterations fully uniform |
| Active batch | 10% globally uniform; 90% selected by largest absolute residual |
| Candidate pool | Four times the residual-selected count; top quarter retained |
| Entropy prior | Fixed after warmup; `4×4×4` blocks, 16 histogram bins, probability floor `0.01` |
| Extra rate-based ranking | Disabled (`error_rate_blend_alpha=0`) |
| Training seeds | Runner default: `42,1,2,3,4` |
| Evaluation seed | `1234`, independent of the training seed |

Integer rounding gives 6,553 uniform voxels and 58,983 residual-selected voxels per batch, from 235,932 candidates. The histogram range is computed separately for each block. A nonzero `adaptive_schedule_k` or `error_rate_blend_alpha` is an optional implementation variant, not part of the default protocol.

## Datasets and starting rate weights

Dimensions below are physical `x×y×z`; RAW storage is `z,y,x`. Only magnetic is included. The source package does not provide download URLs, dataset checksums, or complete preprocessing recipes for the other volumes; obtain the exact files before comparing measurements. In particular, the TACC filename identifies a log-normalized input, and this release does not recreate that preprocessing.

| Dataset / runner name | Expected filename | Dimensions | Starting λ |
| --- | --- | --- | --- |
| ionization | `H+0080_600x248x248_float32.raw` | `600×248×248` | `0.01` |
| chameleon | `chameleon_1024x1024x1080_float32.raw` | `1024×1024×1080` | `0.00115` |
| supernova | `Supernova_432x432x432_float32.raw` | `432×432×432` | `0.016` |
| asteroids | `asteroids_1000x1000x1000_float32.raw` | `1000³` | Explicit choice required |
| magnetic | `magnetic_reconnection_512x512x512_float32.nc` | `512³` | `0.005` |
| tacc | `tacc_turbulence_log_norm_1024x1024x1024_float32.raw` | `1024³` | `0.005` |
| richtmyer | `richtmyer_meshkov_2048x2048x1920_float32.raw` | `2048×2048×1920` | `0.001` |

The six numeric weights above come from the supplied `paper_runs.sh`. Its asteroids weight was `0.046`, whereas the paper's main text states a range ending at `0.03`. There is insufficient evidence to choose a replacement that matches the table. The runner therefore requires `LAMBDA_ASTEROIDS` or `LAMBDA` when asteroids is selected. A deliberately chosen `.046` is permitted for exploring the source operating point, but is not a claim of agreement with the paper's range or current results.

## Multi-seed runner

Run from the repository root, or invoke the script by its path. Relative `DATA` and `RUNS` paths are interpreted from the repository root.

| Control | Default / behavior |
| --- | --- |
| `DATA` | `./data` |
| `RUNS` | `./runs/paper_protocol` |
| `DATASETS` | `magnetic`; space- or comma-separated names from the table |
| `SEEDS` | `42,1,2,3,4`; space- or comma-separated nonnegative integers |
| `DEVICE` | `cuda:0` |
| `PYTHON` | `python`; executable name or path |
| `LAMBDA` | Optional override for every selected dataset |
| `LAMBDA_<DATASET>` | Optional per-dataset override, e.g. `LAMBDA_MAGNETIC`; global `LAMBDA` takes precedence |
| `DRY_RUN` | `0`; set `1` to print commands without loading data or creating files |
| Arguments after `--` | Additional `train.py` arguments, passed as literal shell arguments |

The runner explicitly sets the common protocol rather than relying on changing CLI defaults. Additional arguments may override training settings for an exploration; record those departures when reporting results. Use environment variables for data, output root, seed, device, and λ, as the corresponding CLI overrides are rejected to preserve run identity. No shell string is evaluated as code.

```bash
# Five seeds for two datasets, with separate output folders.
DATA=/path/to/volumes DATASETS="magnetic tacc" bash configs/paper_runs.sh

# An explicitly chosen asteroids experiment; preview first.
DATASETS=asteroids LAMBDA_ASTEROIDS=0.03 DRY_RUN=1 bash configs/paper_runs.sh

# A short exploratory run, distinct from a 20,000-step experiment.
SEEDS=42 RUNS=runs/smoke LAMBDA=0.005 bash configs/paper_runs.sh -- --iterations 10 --log_every 1
```

Outputs use `<RUNS>/<dataset>/lambda_<value>/seed_<seed>/`. The script refuses existing directories; choose a fresh output root for repeats, altered settings, or reruns. Each executed run writes `command.txt` and `train.log` alongside the model files. The script stops on failure and does not compute table statistics. Report the mean and standard deviation of all completed seeds, the chosen standard-deviation convention, and any missing or failed runs; keep the per-seed metadata.

GPU training can vary even with the same seed. In particular, the source verification observed run-to-run changes in the original implementation. Seeds alone do not imply byte-identical models or exact paper metrics.

## Rate estimator and paper notation

The implemented objective is:

```text
MSE + λ × estimated_total_grid_bits / total_grid_parameter_count
```

Level 0 is evaluated densely. For each context-coded level l, the code samples M_l grid vertices with replacement, sums the negative log2 probabilities over their channels, and multiplies that sum by `R_l³ / M_l`. This estimates the rate of the full level before all levels are summed. With the default grids, the 200,000 sampled vertices are allocated as `673,5387,21549,172391` across levels 1–4; level 0 contains 4,096 vertices.

The paper's entropy-loss equation (Eq. 5) describes a direct sampled average and defines its denominator using the sampled parameters. That notation differs from the weighted full-grid estimator implemented here. This release documents the estimator actually used; changing it would change the interpretation and calibration of λ.

## Measurement conventions

- **Model CR:** raw float32 bytes divided by `features.b + rest.pt`. For the no-entropy variant, substitute `features_fp16.pt` for `features.b`.
- **Decoding-bundle CR:** include `metadata.json` in addition. The decoder needs this file for volume shape, configuration, and original range. Timing logs and reconstructed output are excluded.
- **Final training PSNR:** fixed random sample with replacement, seed `1234`, normally 2M voxels; the runner uses 3M for richtmyer, following the supplied configuration. Final evaluation rounds decoder weights through fp16 to match serialization; the no-entropy variant also rounds its grids through fp16. Optional intermediate `eval_every` diagnostics use training precision.
- **Decompression PSNR:** every voxel, evaluated using the saved fp16 decoder weights loaded for computation. The ground-truth file is required to report this value. Label sampled and full-volume results separately. Historical metadata may use an earlier evaluation convention; the supplied compact source evaluated its final decoder before fp16 serialization.
- **Compression time:** synchronized training-loop time plus quantization, arithmetic coding, and feature/weight-file writing time. Input loading, initialization, block-prior construction, final PSNR evaluation, and metadata writing are excluded. Optional `eval_every` diagnostics inside the training loop are included. This is not total command wall time.

Save the input checksum, complete arguments, GPU model, driver, Python/PyTorch/CUDA versions, and package versions with any new reported experiment. The supplied historical metadata is not a complete environment manifest.

## Changes from the supplied compact implementation

| Item | Supplied package | Current default |
| --- | --- | --- |
| Grids | 8–128 for ionization/supernova; 16–256 for other listed datasets | 16–256 for all datasets |
| Learning-rate endpoint | 0 | `1e-5` |
| Active batch | 70% prior-drawn, 30% residual-selected | 10% globally uniform, 90% residual-selected |
| Prior schedule | Sigmoid with slope 10, except selected datasets | Fixed entropy prior after warmup |
| Warmup | Disabled for supernova/asteroids | 1,000 iterations |
| Ionization residual ranking | Additional rate proxy with α=`0.1` | Pure residual, α=`0` |
| Runner | Seven single-seed commands | Selectable datasets and five independent seed directories |

The context-coordinate correction makes both sampled training contexts and dense coding contexts query spatially corresponding coarse-grid locations. The legacy implementation used a transposed convention consistently in both paths. New entropy-model states contain `context_coordinate_order_buf=1`; checkpoints without that buffer, or with value `0`, use the legacy convention on load. This compatibility path preserves the interpretation of old checkpoints rather than converting their learned weights or proving that their bitstreams decode identically on different hardware. Retraining under the corrected convention can change rate–distortion results.

## Verification provenance

Checks performed on this release are listed separately in the [local verification record](verification.md), including their environment and limits.

The supplied 2026-11-30 verification report records H200 checks of the compact implementation: integer-grid decode equality for four existing models, full-volume PSNR for three, and short 1,500-step ionization training comparisons. Those are historical source-package observations. They do not validate the current default changes, constitute a new local rerun, or reproduce all paper tables. Original cluster scripts/logs and a paper-source copy are not included in this release.

The source environment is recorded as Python 3.10 / PyTorch 2.12 / CUDA 13.0 / H200. The local release environment is PyTorch 2.9 / CUDA 12.6 / RTX 4090. Use matching hardware and software for encoding and decoding; neither source records nor local smoke checks establish cross-stack bitstream portability. Hardware must also accommodate the input volume and runtime buffers, not just the compressed representation.

For a clean development environment, install `pytest` separately and run `python -m pytest`. On the local release machine, an unrelated installed `torchtyping` pytest plugin requires disabling automatic external-plugin loading: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest`. This environment workaround is separate from the MAGIC dependencies and is not evidence that any full paper experiment has been rerun.

## Experiment coverage

The release includes training, arithmetic coding, reconstruction, direct volume rendering, and configurable active-sampling/context/no-entropy variants. It does not include a complete benchmark harness for the paper's INR and conventional-compressor baselines, matched-CR/PSNR searches, LPIPS/CD evaluation, all rendering presets, or every ablation and RD point.

In particular, the paper's **fixed 8-bit quantization-aware training with static-histogram arithmetic coding** baseline is absent from the supplied ZIP. `--no_entropy_model` is a different experiment: it disables neural entropy quantization/rate loss and stores grids as fp16. It must not be relabeled as the 8-bit baseline. The package also lacks exact reduced-grid settings for matching all ablation qualities. Results from arbitrary CLI variants should be described as new experiments until the required configurations and evaluations are supplied.
