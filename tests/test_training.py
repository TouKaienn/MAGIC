"""Training contracts for paper defaults, active sampling, and saved precision."""
from types import SimpleNamespace

import pytest
import torch

import train as training
from magic.model import MultiResFeatureGrid
from magic.entropy_model import MultiResLevelContextEntropyModel
from magic.sampling import ActiveVoxelSampler


def _args(**overrides):
    args = dict(active_sampling="entropy_error", points_per_iteration=1000,
                active_warmup_iterations=1000, random_portion=0.1,
                active_candidate_multiplier=4.0, adaptive_schedule_k=0.0,
                iterations=20000, kd_block_size=4, kd_target_n_blocks=1000000,
                kd_n_bins=16, kd_epsilon=0.01, error_rate_blend_alpha=0.0)
    args.update(overrides)
    return SimpleNamespace(**args)


def _parse(extra=()):
    assert hasattr(training, "parse_args"), "CLI arguments must be reusable without starting training"
    return training.parse_args(["--data", "unused.raw", "--save_dir", "unused", *extra])


def _zero_model(coords):
    return torch.zeros(coords.shape[0], 1, device=coords.device)


def test_paper_defaults_define_the_training_protocol():
    args = _parse()
    assert args.feature_grid_shape == "16,32,64,128,256"
    assert args.n_features_per_level == "16,8,8,4,4"
    assert args.min_lr == 1e-5
    assert args.points_per_iteration == 65536
    assert args.active_warmup_iterations == 1000
    assert args.random_portion == 0.1
    assert args.active_candidate_multiplier == 4.0
    assert args.adaptive_schedule_k == 0.0
    assert args.error_rate_blend_alpha == 0.0


@pytest.mark.parametrize("extra", [
    ["--iterations", "0"], ["--points_per_iteration", "0"],
    ["--random_portion", "1.1"], ["--random_portion", "-0.1"],
    ["--active_candidate_multiplier", "0.5"],
    ["--min_lr", "0.02"], ["--lr", "nan"],
    ["--feature_grid_shape", "0,32,64,128,256"],
    ["--n_features_per_level", "1,2"], ["--kd_epsilon", "0"],
    ["--eval_sample_num", "-1"], ["--active_warmup_iterations", "-1"],
])
def test_invalid_training_arguments_fail_before_allocating_a_model(extra):
    assert hasattr(training, "parse_args"), "CLI validation must run before loading a volume"
    with pytest.raises(SystemExit) as exc:
        training.parse_args(["--data", "unused.raw", "--save_dir", "unused", *extra])
    assert exc.value.code == 2


def test_warmup_is_uniform_through_iteration_999():
    volume = torch.zeros(1, 1, 8, 8, 8)
    sampler = ActiveVoxelSampler((8, 8, 8), volume, _args())
    sampler.block_cdf = torch.tensor([0., 0., 0., 0., 0., 0., 0., 1.])
    torch.manual_seed(17)
    expected = torch.randint(0, 512, (1000,))
    torch.manual_seed(17)
    actual = sampler.sample(999, _zero_model, None)
    assert torch.equal(actual, expected)


def test_after_warmup_residuals_use_prior_but_ten_percent_is_globally_uniform():
    volume = torch.zeros(1, 1, 16, 16, 16)
    sampler = ActiveVoxelSampler((16, 16, 16), volume, _args())
    # Give the last spatial block all prior mass. Residual candidates must stay
    # there, while the uniform tail must still explore the rest of the volume.
    sampler.block_cdf = torch.cat((torch.zeros(63), torch.ones(1)))
    torch.manual_seed(23)
    indices = sampler.sample(1000, _zero_model, None)
    in_last_block = ((indices // 256 >= 12) &
                     ((indices // 16) % 16 >= 12) & (indices % 16 >= 12))
    assert indices.numel() == 1000
    assert in_last_block[:900].all()
    assert (~in_last_block[900:]).sum().item() >= 80


def test_sampling_with_replacement_handles_batch_larger_than_volume():
    volume = torch.zeros(1, 1, 4, 4, 4)
    sampler = ActiveVoxelSampler((4, 4, 4), volume,
                                 _args(points_per_iteration=1024, active_warmup_iterations=0))
    indices = sampler.sample(0, _zero_model, None)
    assert indices.shape == (1024,)
    assert 0 <= indices.min() <= indices.max() < 64


def _tiny_model():
    model = MultiResFeatureGrid(dict(feature_grid_shape="2", n_features_per_level="1",
                                    n_layers=1, nodes_per_layer=1, data_min=0., data_max=1.))
    with torch.no_grad():
        model.feature_grid_levels[0].fill_(0.33333)
        for parameter in model.decoder.parameters():
            parameter.fill_(1.0002)
    return model


@pytest.mark.parametrize("no_entropy, expected_value", [(True, 0.333251953125), (False, 0.328125)])
def test_final_psnr_measures_serialized_precision_without_changing_weights(no_entropy, expected_value):
    import inspect
    assert "serialized_precision" in inspect.signature(training.evaluate).parameters
    model = _tiny_model()
    em = MultiResLevelContextEntropyModel([2], [1])
    volume = torch.tensor([0., 1.] * 4).view(1, 1, 2, 2, 2)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    _, mse = training.evaluate(model, em, volume, "cpu", no_entropy_model=no_entropy,
                               serialized_precision=True)
    expected_mse = (expected_value ** 2 + (1 - expected_value) ** 2) / 2
    assert mse == pytest.approx(expected_mse, abs=2e-8)
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])


def test_training_cosine_schedule_reaches_requested_minimum(monkeypatch):
    args = _parse(["--device", "cpu", "--iterations", "2", "--points_per_iteration", "8",
                   "--active_sampling", "none", "--no_entropy_model", "--log_every", "0"])
    optimizers = []
    original_adam = training.optim.Adam

    def record_optimizer(*a, **kw):
        optimizer = original_adam(*a, **kw)
        optimizers.append(optimizer)
        return optimizer

    monkeypatch.setattr(training.optim, "Adam", record_optimizer)
    model = _tiny_model()
    em = MultiResLevelContextEntropyModel([2], [1])
    volume = torch.tensor([0., 1.] * 4).view(1, 1, 2, 2, 2)
    training.train(model, em, volume, (2, 2, 2), args)
    assert all(group["lr"] == pytest.approx(1e-5) for group in optimizers[0].param_groups)
