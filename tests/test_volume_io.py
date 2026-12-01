"""Non-cubic RAW layout and query coordinates."""
import numpy as np
import torch
import pytest

from magic.utils import load_volume, make_coord_grid
from magic.sampling import flat_indices_to_coords


def test_raw_dimensions_are_xyz_with_x_fastest(tmp_path):
    path = tmp_path / 'volume_4x3x2_float32.raw'
    np.arange(24, dtype=np.float32).tofile(path)
    volume, shape, value_range = load_volume(str(path), return_range=True)
    assert shape == (2, 3, 4)
    assert value_range == (0, 23)
    assert volume[0, 0, 0, 0, 0] == -1
    assert volume[0, 0, 1, 2, 3] == 1
    torch.testing.assert_close(volume[0, 0, 0, 1, 0], torch.tensor(8 / 23 - 1))


def test_singleton_axis_coordinates_agree_between_full_and_chunked_queries():
    shape = (1, 2, 3)
    full = make_coord_grid(shape, 'cpu')
    chunked = flat_indices_to_coords(torch.arange(6), shape, 'cpu')
    torch.testing.assert_close(full, chunked, rtol=0, atol=0)


def test_raw_input_must_have_three_dimensions(tmp_path):
    path = tmp_path / 'volume_4x3_float32.raw'
    np.arange(12, dtype=np.float32).tofile(path)
    with pytest.raises(ValueError, match='three|3D|XxYxZ'):
        load_volume(str(path))
