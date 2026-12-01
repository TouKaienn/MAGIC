"""Decode MAGIC checkpoints, optionally evaluate every voxel or export float32 RAW.

    python decompress.py --save_dir runs/x [--data original.raw] [--out recon.raw]

Reconstructions use volume axis order D,H,W (W fastest). Output is restored to
its original value range when metadata or --data supplies that range. Entropy
coding needs the same GPU model and software stack as encoding.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from magic.checkpoint import iter_reconstruction, load_checkpoint
from magic.utils import load_volume


def _synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--data", default=None, help="original volume, for full-volume PSNR")
    parser.add_argument("--out", default=None, help="write float32 RAW in the original value range")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=2 ** 18, help="maximum coordinate queries per batch")
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("--batch must be positive")

    _synchronize(args.device)
    started = time.perf_counter()
    loaded = load_checkpoint(args.save_dir, args.device)
    _synchronize(args.device)
    decode_seconds = time.perf_counter() - started
    metadata = loaded.metadata
    shape = tuple(int(size) for size in metadata["opt"]["full_shape"])
    count = math.prod(shape)
    raw_range = metadata.get("data_min_max_original")
    ground_truth = None
    if args.data:
        ground_truth, gt_shape, raw_range = load_volume(args.data, return_range=True)
        if tuple(gt_shape) != shape:
            raise ValueError(f"Ground-truth shape {gt_shape} differs from checkpoint shape {shape}")
        ground_truth = ground_truth.reshape(-1)
    if args.out and raw_range is None:
        print("[decompress] original value range unknown: writing the model's normalized values")

    squared_error = 0.0
    started = time.perf_counter()
    with ExitStack() as stack:
        output = stack.enter_context(Path(args.out).open("wb")) if args.out else None
        for start, values in iter_reconstruction(loaded.model, loaded.levels, shape,
                                                args.device, batch=args.batch):
            if ground_truth is not None or output is not None:
                values_cpu = values.reshape(-1).cpu()
                if ground_truth is not None:
                    difference = values_cpu.double() - ground_truth[start:start + values_cpu.numel()].double()
                    squared_error += difference.square().sum().item()
                if output is not None:
                    raw = values_cpu.numpy()
                    if raw_range is not None:
                        lo, hi = raw_range
                        raw = (raw + 1.0) * (0.5 * (hi - lo)) + lo
                    np.asarray(raw, dtype=np.float32).tofile(output)
    _synchronize(args.device)
    reconstruct_seconds = time.perf_counter() - started
    feature_bytes = loaded.feature_path.stat().st_size
    rest_bytes = (Path(args.save_dir) / "rest.pt").stat().st_size
    raw_bytes = int(metadata["raw_size_bytes"])
    row = {"bitstream": loaded.feature_path.name,
           "lambda": metadata["args"].get("entropy_lambda"),
           "features_bytes": feature_bytes, "rest_pt_bytes": rest_bytes,
           "cr_features_only": raw_bytes / feature_bytes,
           "cr_total": raw_bytes / (feature_bytes + rest_bytes),
           "decode_time_s": decode_seconds, "reconstruct_time_s": reconstruct_seconds}
    print(f"[decompress] decode {decode_seconds:.2f}s  reconstruct {reconstruct_seconds:.2f}s  "
          f"CR={row['cr_total']:.1f}")
    if ground_truth is not None:
        mse = squared_error / count
        data_range = (ground_truth.max() - ground_truth.min()).item()
        if data_range == 0:
            psnr = float("inf") if mse == 0 else -float("inf")
        else:
            psnr = float(20 * np.log10(data_range) - 10 * np.log10(mse + 1e-30))
        row.update(mse=mse, psnr_db=psnr)
        print(f"[decompress] PSNR (all voxels) = {psnr:.3f} dB")
    if args.out:
        print(f"[decompress] wrote {args.out} {shape} (D,H,W)")
    evaluation_path = Path(args.save_dir) / "decompress_eval.json"
    evaluation_path.write_text(json.dumps({"rows": [row], "raw_size_bytes": raw_bytes}, indent=2))
    print(f"[decompress] evaluation saved to {evaluation_path}")


if __name__ == "__main__":
    main()
