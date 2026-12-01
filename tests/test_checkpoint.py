"""Compatibility tests for saved grids, reconstruction and the renderer adapter."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from magic import MultiResFeatureGrid, MultiResLevelContextEntropyModel, encode_multires_level_ac


def make_run(directory, *, legacy=False, ablation=False):
    directory.mkdir(exist_ok=True)
    opt = dict(feature_grid_shape="2,3", n_features_per_level="1,1", n_layers=1,
               nodes_per_layer=1, data_min=0.0, data_max=1.0, full_shape=[2, 3, 4])
    model = MultiResFeatureGrid(opt)
    with torch.no_grad():
        model.feature_grid_levels[0].copy_(torch.arange(1, 9).view(1, 1, 2, 2, 2))
        model.feature_grid_levels[1].copy_(torch.arange(1, 28).view(1, 1, 3, 3, 3) % 5)
        model.decoder[0].linear.weight.copy_(torch.tensor([[1.0, 0.0]]))
        model.decoder[1].weight.fill_(1.0)
    rest = {k: v.half() for k, v in model.state_dict().items()
            if not k.startswith("feature_grid_levels.")}
    args = {"no_entropy_model": ablation}
    if ablation:
        torch.save({"fg_levels": [g.detach().half() for g in model.levels]},
                   directory / "features_fp16.pt")
    else:
        em = MultiResLevelContextEntropyModel(
            resolutions=[2, 3], n_features=[1, 1], hidden=2, init_scale=1.0,
            init_sigma=4.0, activation="gelu", legacy_context_order=legacy)
        with torch.no_grad():
            em.context_mlps[1].fc1.weight.fill_(0.25)
            em.context_mlps[1].fc1.bias.fill_(-1.5)
            em.context_mlps[1].fc2.weight.copy_(torch.tensor([[1.0, 1.0], [0.1, 0.1]]))
        _, symbols = em.quantize_eval_all(model.levels)
        encode_multires_level_ac(symbols, em, str(directory / "features.b"))
        rest.update({"_em." + k: v for k, v in em.state_dict().items()
                     if not (legacy and k == "context_coordinate_order_buf")})
        if not legacy:
            args.update(context_activation="gelu", ac_distribution="laplace")
    torch.save(rest, directory / "rest.pt")
    meta = dict(args=args, opt=opt, raw_size_bytes=96, data_min_max_original=[10.0, 20.0])
    (directory / "metadata.json").write_text(json.dumps(meta))
    return model


@pytest.mark.parametrize("legacy", [False, True])
def test_shared_loader_roundtrips_new_and_legacy_streams(tmp_path, legacy):
    from magic.checkpoint import load_checkpoint
    source = make_run(tmp_path, legacy=legacy)
    loaded = load_checkpoint(tmp_path, "cpu")
    for actual, expected in zip(loaded.levels, source.levels):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not actual.requires_grad
    coords = torch.tensor([[-1., -1., -1.], [1., -1., -1.], [-1., -1., 1.]])
    torch.testing.assert_close(loaded.model(coords), torch.tensor([[1.], [2.], [5.]]))


def test_missing_decoder_weight_is_rejected(tmp_path):
    from magic.checkpoint import load_checkpoint
    make_run(tmp_path, ablation=True)
    rest = torch.load(tmp_path / "rest.pt", weights_only=True)
    del rest["decoder.1.weight"]
    torch.save(rest, tmp_path / "rest.pt")
    with pytest.raises(RuntimeError, match="decoder.1.weight"):
        load_checkpoint(tmp_path, "cpu")


def test_missing_entropy_parameter_is_rejected(tmp_path):
    from magic.checkpoint import load_checkpoint
    make_run(tmp_path, legacy=True)
    rest = torch.load(tmp_path / "rest.pt", weights_only=True)
    del rest["_em.anchor_mu.0"]
    torch.save(rest, tmp_path / "rest.pt")
    with pytest.raises(RuntimeError, match="anchor_mu.0"):
        load_checkpoint(tmp_path, "cpu")


def test_missing_entropy_configuration_is_rejected(tmp_path):
    from magic.checkpoint import load_checkpoint
    make_run(tmp_path, legacy=True)
    rest = torch.load(tmp_path / "rest.pt", weights_only=True)
    del rest["_em.context_window_buf"]
    torch.save(rest, tmp_path / "rest.pt")
    with pytest.raises(RuntimeError, match="context_window_buf"):
        load_checkpoint(tmp_path, "cpu")


def test_fp16_grid_shape_mismatch_is_rejected(tmp_path):
    from magic.checkpoint import load_checkpoint
    make_run(tmp_path, ablation=True)
    torch.save({"fg_levels": [torch.ones(1, 1, 1, 1, 1)]}, tmp_path / "features_fp16.pt")
    with pytest.raises(ValueError, match="shapes"):
        load_checkpoint(tmp_path, "cpu")


def test_fp16_ablation_reconstructs_in_bounded_coordinate_batches(tmp_path):
    from magic.checkpoint import load_checkpoint, iter_reconstruction, reconstruct_volume
    make_run(tmp_path, ablation=True)
    loaded = load_checkpoint(tmp_path, "cpu")
    chunks = list(iter_reconstruction(loaded.model, loaded.levels, (2, 3, 4), "cpu", batch=5))
    assert [(start, values.numel()) for start, values in chunks] == [(0, 5), (5, 5), (10, 5), (15, 5), (20, 4)]
    expected = torch.tensor([[[1., 7 / 3, 11 / 3, 5.], [2., 10 / 3, 14 / 3, 6.],
                              [3., 13 / 3, 17 / 3, 7.]],
                             [[2., 10 / 3, 14 / 3, 6.], [3., 13 / 3, 17 / 3, 7.],
                              [4., 16 / 3, 20 / 3, 8.]]])
    volume = reconstruct_volume(loaded.model, loaded.levels, (2, 3, 4), "cpu", batch=5)
    torch.testing.assert_close(volume[0, 0], expected)
    assert not volume.requires_grad
    with pytest.raises(ValueError, match="batch"):
        reconstruct_volume(loaded.model, loaded.levels, (2, 3, 4), "cpu", batch=0)


def test_renderer_modes_preserve_axis_order_and_single_query_shape(tmp_path):
    from inr_loader import load_inr
    from renderer import _build_argparser
    make_run(tmp_path, ablation=True)
    args = _build_argparser().parse_args(["--save_dir", str(tmp_path), "--device", "cpu"])
    model = load_inr(args.save_dir, device=args.device, mode=args.inr_mode)
    x = torch.tensor([[-1., -1., 1.]])
    torch.testing.assert_close(model(x), torch.tensor([[5.]]))
    assert model.gradient(x).shape == (1, 3)
    assert model._decoded is None
    model.set_query_mode("decoded")
    torch.testing.assert_close(model(x), torch.tensor([[5.]]))
    assert model.gradient(x).shape == (1, 3)
    model.set_fg_levels([torch.zeros_like(t) for t in model._fg_levels])
    torch.testing.assert_close(model(x), torch.zeros(1, 1))
    torch.testing.assert_close(model.gradient(x), torch.zeros(1, 3))


def test_decompress_cli_writes_raw_and_legacy_evaluation_json(tmp_path):
    make_run(tmp_path, ablation=True)
    output = tmp_path / "reconstruction.raw"
    script = Path(__file__).resolve().parents[1] / "decompress.py"
    result = subprocess.run([sys.executable, str(script), "--save_dir", str(tmp_path),
                             "--device", "cpu", "--batch", "5", "--out", str(output)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    values = np.fromfile(output, dtype=np.float32)
    assert values.shape == (24,)
    np.testing.assert_allclose(values[[0, 3, 12, 23]], [20., 40., 25., 55.])
    evaluation = json.loads((tmp_path / "decompress_eval.json").read_text())
    assert evaluation["raw_size_bytes"] == 96
    assert evaluation["rows"][0]["bitstream"] == "features_fp16.pt"


def test_decompress_evaluates_every_voxel_and_checks_ground_truth_shape(tmp_path):
    make_run(tmp_path, ablation=True)
    ground_truth = tmp_path / "gt_4x3x2_float32.raw"
    np.arange(24, dtype=np.float32).tofile(ground_truth)
    script = Path(__file__).resolve().parents[1] / "decompress.py"
    command = [sys.executable, str(script), "--save_dir", str(tmp_path),
               "--device", "cpu", "--batch", "5", "--data", str(ground_truth)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    row = json.loads((tmp_path / "decompress_eval.json").read_text())["rows"][0]
    # INR(d,h,w)=1+d+h+4w/3; normalized GT=2(12d+4h+w)/23-1.
    errors = [2 - d / 23 + 15 * h / 23 + 86 * w / 69
              for d in range(2) for h in range(3) for w in range(4)]
    expected_mse = sum(error ** 2 for error in errors) / 24
    assert row["mse"] == pytest.approx(expected_mse, rel=1e-6)
    assert row["psnr_db"] == pytest.approx(20 * np.log10(2) - 10 * np.log10(expected_mse))
    wrong_shape = tmp_path / "gt_2x3x4_float32.raw"
    ground_truth.rename(wrong_shape)
    result = subprocess.run(command[:-1] + [str(wrong_shape)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Ground-truth shape" in result.stderr


@pytest.mark.parametrize("zero_error", [False, True])
def test_constant_volume_psnr_has_explicit_infinity_without_log_warning(tmp_path, zero_error):
    make_run(tmp_path, ablation=True)
    if zero_error:
        path = tmp_path / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["opt"].update(data_min=5.0, data_max=5.0)
        path.write_text(json.dumps(metadata))
    ground_truth = tmp_path / "constant_4x3x2_float32.raw"
    np.full(24, 5, dtype=np.float32).tofile(ground_truth)
    script = Path(__file__).resolve().parents[1] / "decompress.py"
    result = subprocess.run([sys.executable, str(script), "--save_dir", str(tmp_path),
                             "--device", "cpu", "--data", str(ground_truth)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "RuntimeWarning" not in result.stderr
    row = json.loads((tmp_path / "decompress_eval.json").read_text())["rows"][0]
    assert row["psnr_db"] == (float("inf") if zero_error else -float("inf"))
