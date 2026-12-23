import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loss_func import avg_constraint, avg_constraint_per_var, crps_pixelwise, energy_loss_two_sample


def test_energy_loss_zero_when_samples_equal_truth():
    x0 = torch.randn(5, 16)
    assert energy_loss_two_sample(x0, x0.clone(), x0.clone()).item() == pytest.approx(0.0, abs=1e-6)


def test_energy_loss_hand_computed_value():
    # 1 sample, 1 dim: x0=0, x=1, xp=3 -> s1 = (1 + 3)/2 = 2, s2 = 2, loss = 2 - 2/2 = 1
    x0, x, xp = torch.tensor([[0.0]]), torch.tensor([[1.0]]), torch.tensor([[3.0]])
    loss, s1, s2 = energy_loss_two_sample(x0, x, xp, verbose=True)
    assert loss.item() == pytest.approx(1.0)
    assert s1.item() == pytest.approx(2.0)
    assert s2.item() == pytest.approx(2.0)


def test_energy_loss_agg_false_returns_per_sample_and_mean_matches():
    torch.manual_seed(0)
    x0, x, xp = torch.randn(3, 8, 8, 8)  # extra dims are vectorized
    per_sample = energy_loss_two_sample(x0, x, xp, agg=False)
    assert per_sample.shape == (8,)
    assert per_sample.mean().item() == pytest.approx(energy_loss_two_sample(x0, x, xp).item(), rel=1e-5)


def test_crps_matches_energy_loss_in_one_dimension():
    torch.manual_seed(0)
    x0, x, xp = torch.randn(3, 10, 1)
    assert crps_pixelwise(x0, x, xp).item() == pytest.approx(energy_loss_two_sample(x0, x, xp).item(), rel=1e-5)


def test_avg_constraint_zero_for_block_upsampled_field():
    torch.manual_seed(0)
    lr = torch.randn(4, 4, 4)
    hr = lr.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)  # 8x8, each 2x2 block = lr pixel
    assert avg_constraint(lr.reshape(4, -1), hr.reshape(4, -1)).item() == pytest.approx(0.0, abs=1e-6)
    assert avg_constraint(lr.reshape(4, -1), (hr + 1).reshape(4, -1)).item() == pytest.approx(4.0, rel=1e-5)  # ||1||_2 over 16 px


def test_avg_constraint_per_var_sums_over_variables():
    torch.manual_seed(0)
    lr = torch.randn(2, 3, 16)
    hr = torch.randn(2, 3, 64)
    expected = sum(avg_constraint(lr[:, i], hr[:, i]) for i in range(3))
    assert avg_constraint_per_var(lr, hr, n_vars=3).item() == pytest.approx(expected.item(), rel=1e-5)
    # flattened (BS, n_vars * pixels) layout gives the same result
    flat = avg_constraint_per_var(lr.reshape(2, -1), hr.reshape(2, -1), n_vars=3)
    assert flat.item() == pytest.approx(expected.item(), rel=1e-5)
