"""MAGIC: train one operating point (one rate weight lambda) on a volume and write
the compressed files.

    loss = MSE(reconstruction) + lambda * rate_bits / n_grid_parameters

Outputs in --save_dir:
    features.b      arithmetic-coded feature grids
    rest.pt         decoder MLP (fp16) + entropy-model state (fp32)
    metadata.json   arguments, data range, PSNR, sizes, CR, timings
Compression ratio = raw volume bytes (float32) / (features.b + rest.pt).
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from magic import (MultiResFeatureGrid, MultiResLevelContextEntropyModel, ActiveVoxelSampler,
                   encode_multires_level_ac, flat_indices_to_coords, load_volume)
from magic.sampling import MODES, ALIASES


def forward(model, entropy_model, x, training: bool, no_entropy_model: bool = False):
    """INR output on quantised grids (noisy in training, rounded at eval) + rate in bits."""
    if no_entropy_model:
        return model(x), x.new_zeros(())
    if training:
        levels_q, bits, _ = entropy_model.quantize_and_rate_all(model.levels)
    else:
        levels_q, x_int = entropy_model.quantize_eval_all(model.levels)
        bits, _ = entropy_model.rate_bits_all_levels(x_int)
    return model(x, levels=levels_q), bits


@torch.no_grad()
def evaluate(model, entropy_model, gt_volume, device, sample_num=0, seed=1234,
             no_entropy_model=False, serialized_precision=False):
    """PSNR on random voxels (fixed seed) or the full volume.

    Final measurements use ``serialized_precision=True``: decoder weights are
    rounded through fp16, as in rest.pt; the no-entropy ablation also rounds its
    grids through fp16. Original trainable parameters are restored afterward.
    """
    full_shape = tuple(gt_volume.shape[2:])
    model.eval()
    gt = gt_volume.to(device)
    data_range = (gt.max() - gt.min()).item()
    if no_entropy_model:
        levels_q = [grid.half().float() for grid in model.levels] if serialized_precision else None
    else:
        levels_q = entropy_model.quantize_eval_all(model.levels)[0]
    original_decoder = None
    if serialized_precision:
        original_decoder = {k: v.clone() for k, v in model.decoder.state_dict().items()}
        model.decoder.load_state_dict({k: v.half().float() if v.dtype == torch.float32 else v
                                       for k, v in original_decoder.items()})
    try:
        batch, n_voxels = 2 ** 18, int(np.prod(full_shape))
        sampled = sample_num is not None and sample_num > 0
        count = int(sample_num) if sampled else n_voxels
        gen = torch.Generator(device=device).manual_seed(int(seed))
        idx = torch.randint(0, n_voxels, (count,), device=device, generator=gen) if sampled else None
        se, flat_gt = torch.zeros((), dtype=torch.float64, device=device), gt.view(-1)
        for i in range(0, count, batch):
            cur = idx[i:i + batch] if sampled else torch.arange(i, min(i + batch, count), device=device)
            pred = model(flat_indices_to_coords(cur, full_shape, device), levels=levels_q)
            se += (pred - flat_gt[cur].unsqueeze(-1)).double().square().sum()
        mse = (se / count).item()
    finally:
        if original_decoder is not None:
            model.decoder.load_state_dict(original_decoder)
    if data_range == 0:
        return (float("inf") if mse == 0 else float("-inf")), mse
    return 20 * np.log10(data_range) - 10 * np.log10(mse + 1e-30), mse


def train(model, entropy_model, gt_volume, full_shape, args):
    device = args.device
    model.train(True)
    # One Adam over INR and entropy model, cosine-annealed to the chosen floor.
    optimizer = optim.Adam([{"params": list(model.feature_grid_levels.parameters()) + list(model.decoder.parameters())},
                            {"params": list(entropy_model.parameters())}],
                           lr=args.lr, betas=(0.9, 0.99), eps=1e-15)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iterations,
                                                    eta_min=args.min_lr)
    n_grid_params = sum(p.numel() for p in model.feature_grid_levels)
    lam = 0.0 if args.no_entropy_model else args.entropy_lambda
    print(f"[train] iters={args.iterations}  grid_params={n_grid_params}  "
          f"em_params={sum(p.numel() for p in entropy_model.parameters())}  sampling={args.active_sampling}")

    gt_volume = gt_volume.to(device)
    flat_gt = gt_volume.view(-1)
    sampler = ActiveVoxelSampler(full_shape, gt_volume, args)
    psnr_history = []
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for it in range(args.iterations):
        idx = sampler.sample(it, model, entropy_model)
        x = flat_indices_to_coords(idx, full_shape, device)
        y_gt = flat_gt[idx].unsqueeze(-1)

        optimizer.zero_grad()
        y_pred, rate_bits = forward(model, entropy_model, x, training=True,
                                    no_entropy_model=args.no_entropy_model)
        rec_loss = F.mse_loss(y_pred, y_gt)
        loss = rec_loss + lam * rate_bits / n_grid_params if lam > 0 else rec_loss
        loss.backward()
        optimizer.step()
        scheduler.step()

        if args.log_every and it % args.log_every == 0:
            print(f"  it={it:5d}  mse={rec_loss.item():.4e}  rate={rate_bits.item():.2e} bits  "
                  f"bits/param={rate_bits.item() / n_grid_params:.3f}", flush=True)
        if args.eval_every > 0 and it % args.eval_every == 0:
            p, _ = evaluate(model, entropy_model, gt_volume, device, args.eval_sample_num_train,
                            args.eval_seed, args.no_entropy_model)
            psnr_history.append({"it": it, "psnr_db": float(p)})
            model.train(True)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    print(f"[train] done in {elapsed:.1f}s")
    return elapsed, psnr_history


def _decoder_state(model):
    return {k: (v.half() if v.dtype == torch.float32 else v)
            for k, v in model.state_dict().items() if "feature_grid_levels" not in k}


def save_compressed(model, entropy_model, save_dir: Path):
    """features.b = AC-coded integer grids; rest.pt = decoder (fp16) + entropy model (fp32,
    must stay fp32 so encoder and decoder compute identical CDFs)."""
    model.eval()
    _, x_int = entropy_model.quantize_eval_all(model.levels)
    feat_bytes = encode_multires_level_ac(x_int, entropy_model, output_path=str(save_dir / "features.b"))
    rest = _decoder_state(model)
    rest.update({f"_em.{k}": v for k, v in entropy_model.state_dict().items()})
    torch.save(rest, save_dir / "rest.pt")
    return {"features_bytes": feat_bytes, "rest_pt_bytes": (save_dir / "rest.pt").stat().st_size}


def save_uncompressed(model, save_dir: Path):
    """Ablation 'w/o neural entropy model': grids stored as raw fp16, decoder in rest.pt."""
    model.eval()
    torch.save({"fg_levels": [t.detach().half().cpu() for t in model.levels]}, save_dir / "features_fp16.pt")
    torch.save(_decoder_state(model), save_dir / "rest.pt")
    return {"features_bytes": (save_dir / "features_fp16.pt").stat().st_size,
            "rest_pt_bytes": (save_dir / "rest.pt").stat().st_size}


def parse_args(argv=None):
    """Parse and validate a run before loading data or allocating feature grids."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help=".nc or .raw (name_XxYxZ_float32.raw) volume")
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)

    g = ap.add_argument_group("INR")
    g.add_argument("--feature_grid_shape", default="16,32,64,128,256", help="grid resolution of each level")
    g.add_argument("--n_features_per_level", default="16,8,8,4,4", help="channels of each level")
    g.add_argument("--n_layers", type=int, default=2, help="hidden layers of the decoder MLP")
    g.add_argument("--nodes_per_layer", type=int, default=64)

    g = ap.add_argument_group("optimisation")
    g.add_argument("--iterations", type=int, default=20000)
    g.add_argument("--points_per_iteration", type=int, default=2 ** 16)
    g.add_argument("--lr", type=float, default=0.01, help="initial Adam learning rate")
    g.add_argument("--min_lr", type=float, default=1e-5, help="final cosine-schedule learning rate")
    g.add_argument("--entropy_lambda", type=float, default=1e-3, help="rate weight (sweep for an RD curve)")
    g.add_argument("--no_entropy_model", action="store_true",
                   help="ablation: no quantisation / rate loss / entropy coding (grids stored as fp16)")

    g = ap.add_argument_group("entropy model")
    g.add_argument("--ac_distribution", default="laplace", choices=["laplace", "gaussian"])
    g.add_argument("--multires_context_hidden", type=int, default=16, help="width of the context MLPs")
    g.add_argument("--multires_context_window", type=int, default=2,
                   help="number of coarser levels used as context (0 = all)")
    g.add_argument("--multires_context_start_level", type=int, default=1,
                   help="levels below this use the anchor prior only")
    g.add_argument("--context_activation", default="gelu", choices=["gelu", "relu"])
    g.add_argument("--multires_sample_num", type=int, default=200000,
                   help="nodes per step for the sampled training rate (0 = exact dense rate)")
    g.add_argument("--init_scale", type=float, default=64.0, help="initial quantisation scale (step = 1/scale)")
    g.add_argument("--init_sigma", type=float, default=4.0)
    g.add_argument("--likelihood_clamp_min", type=float, default=1e-12)

    g = ap.add_argument_group("active sampling")
    g.add_argument("--active_sampling", default="entropy_error", choices=list(MODES) + list(ALIASES))
    g.add_argument("--random_portion", type=float, default=0.1,
                   help="globally uniform batch fraction; the rest is top-residual (error modes)")
    g.add_argument("--active_candidate_multiplier", type=float, default=4.0,
                   help="candidate pool = multiplier x top-residual count")
    g.add_argument("--active_warmup_iterations", type=int, default=1000, help="uniform sampling first")
    g.add_argument("--adaptive_schedule_k", type=float, default=0.0,
                   help="legacy optional uniform-to-prior sigmoid slope (0: fixed prior after warmup)")
    g.add_argument("--kd_block_size", type=int, default=4, help="block edge for the entropy prior (0 = auto)")
    g.add_argument("--kd_target_n_blocks", type=int, default=1_000_000, help="target block count when auto")
    g.add_argument("--kd_n_bins", type=int, default=16)
    g.add_argument("--kd_epsilon", type=float, default=0.01, help="probability floor for zero-entropy blocks")
    g.add_argument("--error_rate_blend_alpha", type=float, default=0.0,
                   help="legacy optional residual / rate^alpha ranking (paper default 0: residual only)")

    g = ap.add_argument_group("evaluation / logging")
    g.add_argument("--eval_sample_num", type=int, default=2_000_000, help="voxels for the final PSNR (0 = all)")
    g.add_argument("--eval_seed", type=int, default=1234)
    g.add_argument("--eval_every", type=int, default=0)
    g.add_argument("--eval_sample_num_train", type=int, default=500000)
    g.add_argument("--log_every", type=int, default=2000)
    args = ap.parse_args(argv)
    args.active_sampling = ALIASES.get(args.active_sampling, args.active_sampling)
    try:
        resolutions = [int(value) for value in args.feature_grid_shape.split(",")]
        features = [int(value) for value in args.n_features_per_level.split(",")]
    except ValueError:
        ap.error("grid resolutions and feature channels must be comma-separated positive integers")
    if not resolutions or len(resolutions) != len(features) or any(value <= 0 for value in resolutions + features):
        ap.error("grid resolutions and feature channels must be positive and have matching lengths")
    if any(right <= left for left, right in zip(resolutions, resolutions[1:])):
        ap.error("feature_grid_shape must list strictly increasing resolutions")
    for name in ("iterations", "points_per_iteration", "n_layers", "nodes_per_layer",
                 "multires_context_hidden", "multires_context_start_level", "kd_target_n_blocks", "kd_n_bins"):
        if getattr(args, name) <= 0:
            ap.error(f"--{name} must be positive")
    for name in ("active_warmup_iterations", "multires_sample_num", "multires_context_window",
                 "kd_block_size", "eval_sample_num", "eval_sample_num_train", "eval_every", "log_every"):
        if getattr(args, name) < 0:
            ap.error(f"--{name} must be nonnegative")
    for name in ("lr", "min_lr", "entropy_lambda", "random_portion", "active_candidate_multiplier",
                 "adaptive_schedule_k", "error_rate_blend_alpha", "init_scale", "init_sigma",
                 "likelihood_clamp_min", "kd_epsilon"):
        if not math.isfinite(getattr(args, name)):
            ap.error(f"--{name} must be finite")
    if args.lr <= 0 or not 0 <= args.min_lr <= args.lr:
        ap.error("learning rates must satisfy 0 <= min_lr <= lr and lr > 0")
    if not 0 <= args.random_portion <= 1:
        ap.error("--random_portion must be between 0 and 1")
    if args.active_candidate_multiplier < 1:
        ap.error("--active_candidate_multiplier must be at least 1")
    if args.entropy_lambda < 0 or args.error_rate_blend_alpha < 0:
        ap.error("entropy_lambda and error_rate_blend_alpha must be nonnegative")
    if args.init_scale <= 0 or args.init_sigma <= 0 or args.kd_epsilon <= 0:
        ap.error("init_scale, init_sigma, and kd_epsilon must be positive")
    if not 0 < args.likelihood_clamp_min < 1:
        ap.error("--likelihood_clamp_min must be between 0 and 1")
    if args.no_entropy_model and args.error_rate_blend_alpha > 0:
        ap.error("legacy rate-based ranking requires the entropy model")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)

    gt_volume, full_shape, raw_range = load_volume(args.data, return_range=True)
    data_min, data_max = float(gt_volume.min()), float(gt_volume.max())
    print(f"[data] {args.data} shape={full_shape}")
    opt = {"feature_grid_shape": args.feature_grid_shape, "n_features_per_level": args.n_features_per_level,
           "n_layers": args.n_layers, "nodes_per_layer": args.nodes_per_layer,
           "full_shape": tuple(full_shape), "data_min": data_min, "data_max": data_max}

    model = MultiResFeatureGrid(opt).to(args.device)
    entropy_model = MultiResLevelContextEntropyModel(
        resolutions=model.resolutions, n_features=model.n_features_per_level,
        hidden=args.multires_context_hidden, distribution=args.ac_distribution,
        init_scale=args.init_scale, init_sigma=args.init_sigma,
        context_window=args.multires_context_window, sample_num=args.multires_sample_num,
        context_start_level=args.multires_context_start_level, activation=args.context_activation,
        likelihood_clamp_min=args.likelihood_clamp_min).to(args.device)

    elapsed, psnr_history = train(model, entropy_model, gt_volume, full_shape, args)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    raw_size = int(np.prod(full_shape)) * 4
    psnr, mse = evaluate(model, entropy_model, gt_volume, args.device, args.eval_sample_num,
                         args.eval_seed, args.no_entropy_model, serialized_precision=True)
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize(args.device)
    t0 = time.perf_counter()
    sizes = save_uncompressed(model, save_dir) if args.no_entropy_model else \
        save_compressed(model, entropy_model, save_dir)
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize(args.device)
    encode_s = time.perf_counter() - t0
    total = sizes["features_bytes"] + sizes["rest_pt_bytes"]
    evaluation_scope = "sampled_voxels" if args.eval_sample_num > 0 else "full_volume"
    result = {"lambda": None if args.no_entropy_model else args.entropy_lambda, "psnr_db": psnr, "mse": mse,
              "evaluation_scope": evaluation_scope, "evaluation_sample_num": args.eval_sample_num or int(np.prod(full_shape)),
              "evaluation_seed": args.eval_seed if args.eval_sample_num > 0 else None,
              "evaluation_precision": "serialized_fp16_decoder", "cr_basis": "features_plus_rest",
              **sizes, "cr_total": raw_size / total, "train_time_s": elapsed, "encode_time_s": encode_s,
              "compress_time_s": elapsed + encode_s}
    if args.no_entropy_model:
        result["evaluation_precision"] = "serialized_fp16_decoder_and_grids"
    environment = {"torch": str(torch.__version__), "cuda": torch.version.cuda, "device": str(args.device)}
    if torch.device(args.device).type == "cuda":
        environment["device_name"] = torch.cuda.get_device_name(torch.device(args.device))
    meta = {"format_version": 2, "args": vars(args), "opt": opt, "environment": environment,
            "raw_size_bytes": raw_size, "data_min_max_original": list(raw_range), "training_time_s": elapsed,
            "psnr_history": psnr_history, "evaluations": [result]}
    (save_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"features={sizes['features_bytes'] / 1024:.1f} KB  rest.pt={sizes['rest_pt_bytes'] / 1024:.1f} KB  "
          f"CR(features+rest)={raw_size / total:.1f}  PSNR({evaluation_scope}, stored precision)={psnr:.3f} dB  "
          f"compress_time={elapsed + encode_s:.1f}s")
    package_bytes = total + (save_dir / "metadata.json").stat().st_size
    print(f"package bytes (including metadata.json)={package_bytes}  CR(package)={raw_size / package_bytes:.1f}")


if __name__ == "__main__":
    main()
