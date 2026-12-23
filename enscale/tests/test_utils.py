import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import (
    PRIMITIVE_STATS,
    apply_variable_transform,
    compute_rank_histogram,
    day_of_year_vectorized,
    extract_random_patch,
    get_mode_from_kernel_size,
    is_leap_year,
    primitive_normalise,
    primitive_unnormalise,
    reverse_variable_transform,
    vectorize,
)


def test_vectorize_shapes():
    assert vectorize(torch.zeros(5)).shape == (5, 1)
    assert vectorize(torch.zeros(5, 3)).shape == (5, 3)
    assert vectorize(torch.zeros(5, 2, 4, 4)).shape == (5, 32)
    assert vectorize(torch.zeros(5, 2, 4, 4), multichannel=True).shape == (5, 2, 16)


def test_is_leap_year():
    years = np.array([1900, 2000, 2023, 2024])
    assert is_leap_year(years).tolist() == [False, True, False, True]


def test_day_of_year_vectorized():
    months = np.array([1, 2, 3, 12, 3, 12])
    days = np.array([1, 29, 1, 31, 1, 31])
    leap = np.array([True, True, True, True, False, False])
    assert day_of_year_vectorized(months, days, leap).tolist() == [1, 60, 61, 366, 60, 365]
    assert day_of_year_vectorized(months, days, leap, consider_leap=False).tolist() == [1, 60, 60, 365, 60, 365]


@pytest.mark.parametrize("var", ["tas", "pr", "rsds", "sfcWind", "psl"])
def test_primitive_normalise_roundtrip(var):
    mean, std = PRIMITIVE_STATS[var]
    x = mean + std * torch.randn(10)  # realistic range for the variable (float32 precision)
    z = primitive_normalise(x, var)
    assert z.abs().max() < 10
    assert torch.allclose(primitive_unnormalise(z, var), x, rtol=1e-5, atol=1e-4)


def test_variable_transform_roundtrip():
    x = torch.rand(10) * 20
    sqrt_cfg = {"pr": True, "tas": False}
    assert torch.allclose(apply_variable_transform(x, "pr", sqrt_cfg), torch.sqrt(x))
    assert torch.equal(apply_variable_transform(x, "tas", sqrt_cfg), x)
    for var in ("pr", "tas", "rsds"):
        assert torch.allclose(reverse_variable_transform(apply_variable_transform(x, var, sqrt_cfg), var, sqrt_cfg), x, atol=1e-5)


def test_get_mode_from_kernel_size():
    assert get_mode_from_kernel_size(1) == "hr"
    assert get_mode_from_kernel_size(16) == "hr_avg"
    assert get_mode_from_kernel_size(4) == "hr_avg_4"
    with pytest.raises(ValueError):
        get_mode_from_kernel_size(3)


def test_extract_random_patch_fixed_position():
    x = torch.arange(64.0).reshape(1, 64)  # 8x8 image
    # input is zero-padded by patch_size on each side, so offset patch_size = original top-left corner
    patch = extract_random_patch(x, patch_size=2, top=2, left=2)
    assert patch.tolist() == [[0.0, 1.0, 8.0, 9.0]]


def test_rank_histogram_truth_always_lowest():
    truth = np.zeros(50)
    forecasts = np.random.default_rng(0).uniform(1, 2, size=(9, 50))
    (counts, _), mean_rank, var_rank = compute_rank_histogram(truth, forecasts)
    assert counts.tolist() == [50] + [0] * 9
    assert mean_rank == 1 and var_rank == 0
