# Historical magnetic example

This directory contains a pre-existing magnetic-reconnection model from the earlier release. It is retained as an example artifact; it was not trained with this release's updated defaults or versioned context-coordinate correction, and it is not the current paper's multi-seed table row.

The accompanying metadata records:

| Item | Recorded value |
| --- | --- |
| Input shape | `512×512×512`, float32 |
| Raw bytes | `536870912` |
| Grid resolutions / channels | `16,32,64,128,256` / `16,8,8,4,4` |
| Rate weight / iterations | `0.005` / `20000` |
| `features.b` bytes | `137949` |
| `rest.pt` bytes | `32615` |
| Model CR | `3147.621491` |
| Training evaluation PSNR | `46.119575` dB |

These are values read from the supplied metadata, not measurements rerun for this release. The metadata does not identify the training seed, complete sampling configuration, original value range, or full software environment. It therefore cannot support an exact training-reproduction claim. Decoder fp16 serialization and full-volume evaluation can also change PSNR relative to a training-time sampled result.

Keep `features.b`, `rest.pt`, and `metadata.json` together. The model CR above counts only the first two files (170,564 bytes); the complete decoding bundle also includes metadata. This README is documentation, not decoding payload.

```bash
# Run from the repository root, on a compatible encoder/decoder stack.
python decompress.py --save_dir example_run --data data/magnetic_reconnection_512x512x512_float32.nc --out example_run/reconstruction.raw

python renderer.py --save_dir example_run --state magnetic_state.json --tf_range=0,1 --hw 1024,1024 --img_name example.png
```

The decoder selects the legacy coordinate convention for unversioned checkpoints. Arithmetic decoding still depends on identical probability calculations; compatibility across GPU models or software versions is not guaranteed. Supplying `--data` lets the decoder recover the original range missing from this legacy metadata as well as compute full-volume PSNR. For a new model using current settings, follow the [main README](../README.md).
