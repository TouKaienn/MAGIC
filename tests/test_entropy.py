"""Spatial context and bitstream regressions on tiny grids."""
import torch

from magic.entropy_model import MultiResLevelContextEntropyModel, _sample_levels_at
from magic.ac_codec import encode_multires_level_ac, decode_multires_level_ac


def test_context_nodes_keep_spatial_correspondence():
    grid = torch.arange(8, dtype=torch.float32).view(1, 1, 2, 2, 2)
    sampled = _sample_levels_at([grid], 2, torch.device('cpu'))[0]
    torch.testing.assert_close(sampled, grid, rtol=0, atol=0)


def test_legacy_context_order_is_explicit_and_serialized():
    grid = torch.arange(8, dtype=torch.float32).view(1, 1, 2, 2, 2)
    legacy = _sample_levels_at([grid], 2, 'cpu', legacy_context_order=True)[0]
    torch.testing.assert_close(legacy, grid.transpose(2, 4), rtol=0, atol=0)
    current = MultiResLevelContextEntropyModel([2, 4], [2, 1])
    old = MultiResLevelContextEntropyModel([2, 4], [2, 1], legacy_context_order=True)
    assert current.state_dict()['context_coordinate_order_buf'].item() == 1
    assert old.state_dict()['context_coordinate_order_buf'].item() == 0


def test_paper_entropy_sample_counts():
    em = MultiResLevelContextEntropyModel([16, 32, 64, 128, 256], [16, 8, 8, 4, 4], sample_num=200000)
    assert em._sample_num_per_level == [0, 673, 5387, 21549, 172391]


def test_arithmetic_roundtrip_with_nonconstant_context(tmp_path):
    torch.manual_seed(7)
    em = MultiResLevelContextEntropyModel([2, 4], [2, 1], hidden=4)
    with torch.no_grad():
        em.context_mlps[1].fc2.weight.normal_(0, 0.1)
    grids = [torch.randn(1, 2, 2, 2, 2) * 0.03, torch.randn(1, 1, 4, 4, 4) * 0.03]
    _, symbols = em.quantize_eval_all(grids)
    path = tmp_path / 'features.b'
    size = encode_multires_level_ac(symbols, em, str(path))
    decoded = decode_multires_level_ac(str(path), em)
    assert size == path.stat().st_size
    for expected, actual in zip(symbols, decoded):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_sampled_context_uses_same_grid_location(monkeypatch):
    import math
    em = MultiResLevelContextEntropyModel([2, 2], [1, 1], hidden=1,
                                          init_scale=1, sample_num=1, activation='relu')
    with torch.no_grad():
        mlp = em.context_mlps[1]
        mlp.fc1.weight.fill_(1)
        mlp.fc1.bias.zero_()
        mlp.fc2.weight.zero_()
        mlp.fc2.weight[0, 0] = 1
        mlp.fc2.bias.zero_()
    # Choose tensor location [D=0,H=0,W=1], where the coarse feature equals 1.
    draws = iter([torch.tensor([0]), torch.tensor([0]), torch.tensor([1])])
    monkeypatch.setattr(torch, 'randint', lambda *args, **kwargs: next(draws))
    coarse = torch.arange(8, dtype=torch.float32).view(1, 1, 2, 2, 2)
    fine = torch.zeros_like(coarse)
    bits = em._rate_bits_level_sampled(1, [coarse, fine])
    probability = 0.5 * (math.exp(-0.5) - math.exp(-1.5))
    torch.testing.assert_close(bits, torch.tensor(-8 * math.log2(probability)))
