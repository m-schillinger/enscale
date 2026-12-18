"""
Comprehensive dataloading & preprocessing test suite for `data_v2.py`.

Can be run either with pytest or directly as a Python script:
    pytest -v tests/test_dataloading_v2.py
    python tests/test_dataloading_v2.py
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import traceback

import numpy as np
import pytest
import torch
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_v2 import (  # noqa: E402
    DownscalingDatasetV2,
    PreprocessorV2,
    RunSpecV2,
    build_dataset_v2,
    build_reader_v2,
    get_data_v2,
    get_inference_data_v2,
    get_preproc_input_dims_v2,
    unwrap_base_dataset_v2,
)
from load_config_v2 import (  # noqa: E402
    load_config_v2,
    load_train_and_inference_config_v2,
)
from tests.create_dummy_data import (  # noqa: E402
    DEFAULT_ERA5_DIR,
    DEFAULT_OUT_DIR,
    create_all_dummy_data,
)
from utils import correct_units, get_rcm_gcm_combinations, unnormalise  # noqa: E402


CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DUMMY_DATA_DIR = DEFAULT_OUT_DIR

# Spatial constants matching tests/create_dummy_data.py:
HR_SIDE = 32          # 32 x 32 = 1024
LR_SIDE = 8           # 8 x 8 = 64
LR_PIXELS = LR_SIDE * LR_SIDE
HR_PIXELS = HR_SIDE * HR_SIDE


@pytest.fixture(scope="session", autouse=True)
def ensure_dummy_data() -> Path:
    """Create the miniature NetCDF + norm_stats tree once if not yet present."""
    marker = DUMMY_DATA_DIR / "cordex_ensemble" / "train_norm_unif"
    if not marker.exists() or not any(marker.glob("*.nc")):
        create_all_dummy_data(era5_dir=DEFAULT_ERA5_DIR, out_dir=DUMMY_DATA_DIR)
    return DUMMY_DATA_DIR


# ---------------------------------------------------------------------------
# 1. SinglePairReaderV2 tests
# ---------------------------------------------------------------------------

def test_single_pair_combined_and_per_var_equivalence():
    """Option A (combined file) and Option B (per-var file map) yield identical tensors."""
    cfg_a = load_config_v2(str(CONFIG_DIR / "config_dummy_single_pair.yaml"))
    loader_a, val_a = get_data_v2(cfg_a, shuffle=False, validation_size=cfg_a.training.validation_size)

    # 20 total samples split 80/20 -> 16 train, 4 val
    assert len(loader_a.dataset) == 16
    assert val_a is not None and len(val_a.dataset) == 4

    lr_dims, n_time, one_hot_dim = get_preproc_input_dims_v2(loader_a)
    assert lr_dims == [LR_PIXELS, LR_PIXELS]
    assert n_time == 5
    assert one_hot_dim == 0

    x_a, z_a, y_a = next(iter(loader_a))
    assert x_a.shape == (4, 2 * LR_PIXELS + 5)
    # kernel_size_lr=4 on 32x32 HR -> 8x8=64 coarse pixels; kernel_size_hr=1 -> 1024 HR pixels
    assert z_a.shape == (4, 2, (HR_SIDE // 4) ** 2)
    assert y_a.shape == (4, 2, HR_PIXELS)
    assert torch.isfinite(x_a).all() and torch.isfinite(z_a).all() and torch.isfinite(y_a).all()

    # Option B: per-variable file map
    cfg_b = deepcopy(cfg_a)
    sp_dir = DUMMY_DATA_DIR / "single_pair"
    cfg_b.data.single_pair.lr_file = None
    cfg_b.data.single_pair.hr_file = None
    cfg_b.data.single_pair.lr_files = {
        "tas": str(sp_dir / "tas_lr.nc"),
        "pr": str(sp_dir / "pr_lr.nc"),
    }
    cfg_b.data.single_pair.hr_files = {
        "tas": str(sp_dir / "tas_hr.nc"),
        "pr": str(sp_dir / "pr_hr.nc"),
    }
    ds_full_a = build_dataset_v2(cfg_a, split="train")
    ds_full_b = build_dataset_v2(cfg_b, split="train")
    assert len(ds_full_a) == len(ds_full_b) == 20
    for idx in (0, 9, 19):
        xa, za, ya = ds_full_a[idx]
        xb, zb, yb = ds_full_b[idx]
        assert torch.allclose(xa, xb)
        assert torch.allclose(za, zb)
        assert torch.allclose(ya, yb)


def test_single_pair_mode_override_and_lr_only_inference():
    """Mode-specific file overrides and LR-only inference (no HR file configured) work."""
    cfg = load_config_v2(str(CONFIG_DIR / "config_dummy_single_pair.yaml"))
    sp_dir = DUMMY_DATA_DIR / "single_pair"

    # Configure test override + LR-only inference override (no HR file at all!)
    cfg.data.single_pair.hr_file = None
    cfg.data.train.hr_files = {
        "tas": str(sp_dir / "combined_hr.nc"),
        "pr": str(sp_dir / "combined_hr.nc"),
    }
    cfg.inference.data_modes.test.default.lr_files = {
        "tas": str(sp_dir / "test_combined_lr.nc"),
        "pr": str(sp_dir / "test_combined_lr.nc"),
    }
    cfg.inference.data_modes.test.default.hr_files = {
        "tas": str(sp_dir / "test_combined_hr.nc"),
        "pr": str(sp_dir / "test_combined_hr.nc"),
    }
    cfg.inference.data_modes.inference.default.lr_files = {
        "tas": str(sp_dir / "inference_only_lr.nc"),
        "pr": str(sp_dir / "inference_only_lr.nc"),
    }

    test_loader = get_inference_data_v2(cfg, split="test", with_targets=True)
    assert len(test_loader.dataset) == 6
    x_te, _, y_te = next(iter(test_loader))
    assert x_te.shape[0] == 4 and y_te.shape == (4, 2, HR_PIXELS)

    # Pure LR-only inference: HR map is empty, time is inferred from LR
    inf_loader = get_inference_data_v2(cfg, split="inference", with_targets=False)
    assert len(inf_loader.dataset) == 5
    x_inf, z_inf, y_inf = next(iter(inf_loader))
    assert x_inf.shape == (4, 2 * LR_PIXELS + 5)
    assert torch.all(z_inf == 0.0) and torch.all(y_inf == 0.0)


def test_length_mismatch_between_lr_and_hr_raises():
    """Mismatched sample length between LR (20 steps) and HR (6 steps) raises ValueError."""
    cfg = load_config_v2(str(CONFIG_DIR / "config_dummy_single_pair.yaml"))
    cfg.data.single_pair.hr_file = str(DUMMY_DATA_DIR / "single_pair" / "mismatched_length_hr.nc")

    with pytest.raises(ValueError, match="HR sample length mismatch"):
        build_dataset_v2(cfg, split="train", inference_mode=False)


# ---------------------------------------------------------------------------
# 2. PatternReaderV2 & Inference Submodes tests
# ---------------------------------------------------------------------------

def test_pattern_multifile_glob_concat_and_validation_folder():
    """PatternReaderV2 concatenates _p1 + _p2 along time and loads valid/ when validation_size=0."""
    cfg = load_config_v2(str(CONFIG_DIR / "config_dummy_pattern.yaml"))
    train_loader, val_loader = get_data_v2(cfg, shuffle=False, validation_size=cfg.training.validation_size)

    # p1 (10 days) + p2 (10 days) = 20 days; valid folder = 6 days
    assert len(train_loader.dataset) == 20
    assert val_loader is not None and len(val_loader.dataset) == 6

    x, z, y = next(iter(train_loader))
    assert x.shape == (4, 2 * LR_PIXELS + 5)
    # kernel_size_lr=4 -> 8x8=64; kernel_size_hr=2 -> 16x16=256
    assert z.shape == (4, 2, (HR_SIDE // 4) ** 2)
    assert y.shape == (4, 2, (HR_SIDE // 2) ** 2)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()

    # Verify leap-day handling in train time features (2020-02-20 .. 2020-03-10 includes Feb 29 at idx 9)
    base_ds = unwrap_base_dataset_v2(train_loader)
    doy_col = base_ds.x[:, 2 * LR_PIXELS]  # first time feature is DOY
    # 2020-02-28 -> DOY 59, 2020-02-29 -> DOY 60, 2020-03-01 -> DOY 61
    assert doy_col[8].item() == pytest.approx(59.0)
    assert doy_col[9].item() == pytest.approx(60.0)
    assert doy_col[10].item() == pytest.approx(61.0)

    # Disallowing multi-file on a glob that matches 2 files must raise ValueError
    cfg_strict = deepcopy(cfg)
    cfg_strict.data.pattern.allow_multi_file = False
    with pytest.raises(ValueError, match="allow_multi_file=False"):
        build_dataset_v2(cfg_strict, split="train")

    # Non-existent validation folder gracefully returns val_loader=None when validation_size=0
    cfg_no_val = deepcopy(cfg)
    cfg_no_val.data.validation.folder = "non_existent_valid_folder"
    _, val_none = get_data_v2(cfg_no_val, shuffle=False, validation_size=0.0)
    assert val_none is None


def test_pattern_inference_inheritance_submodes_and_lr_only():
    """Config inheritance + test submodes + LR-only inference submode (`new_region_a`) work."""
    cfg = load_config_v2(str(CONFIG_DIR / "config_dummy_inference.yaml"))
    cfg_merged = load_train_and_inference_config_v2(
        str(CONFIG_DIR / "config_dummy_pattern.yaml"),
        str(CONFIG_DIR / "config_dummy_inference.yaml"),
    )
    assert cfg.inference.submode == cfg_merged.inference.submode == "new_region_a"

    # Test default & named submodes with targets
    for submode in (None, "interpolation_2030s", "extrapolation_2090s"):
        loader = get_inference_data_v2(cfg, split="test", submode=submode, with_targets=True)
        assert len(loader.dataset) == 6
        xb, zb, yb = next(iter(loader))
        assert torch.isfinite(xb).all() and torch.isfinite(zb).all() and torch.isfinite(yb).all()

    # Verify interpolation vs extrapolation actually loaded different data
    ds_interp = get_inference_data_v2(cfg, split="test", submode="interpolation_2030s", with_targets=True).dataset
    ds_extrap = get_inference_data_v2(cfg, split="test", submode="extrapolation_2090s", with_targets=True).dataset
    assert not torch.allclose(ds_interp[0][0], ds_extrap[0][0])

    # Unknown submode raises KeyError
    with pytest.raises(KeyError, match="Unknown test submode"):
        get_inference_data_v2(cfg, split="test", submode="does_not_exist", with_targets=True)

    # Pure LR-only inference on `new_region_a` (folder has NO *_hr.nc files!)
    inf_loader = get_inference_data_v2(cfg, split="inference", submode="new_region_a", with_targets=False)
    assert len(inf_loader.dataset) == 5
    x_inf, z_inf, y_inf = next(iter(inf_loader))
    assert x_inf.shape == (4, 2 * LR_PIXELS + 5)
    assert torch.isfinite(x_inf).all()
    assert torch.all(z_inf == 0.0) and torch.all(y_inf == 0.0)

    # Also test NaN target placeholders directly on DownscalingDatasetV2
    reader = build_reader_v2(cfg)
    preproc = PreprocessorV2(cfg.data.preprocessing)
    ds_nan = DownscalingDatasetV2(
        reader=reader,
        preproc=preproc,
        run=RunSpecV2(),
        variables_lr=["tas", "pr"],
        variables_hr=["tas", "pr"],
        kernel_size_lr=4,
        kernel_size_hr=2,
        split="inference",
        submode="new_region_a",
        include_time=True,
        include_year=True,
        inference_mode=True,
        inference_fill_value="nan",
    )
    assert ds_nan.n_time_features == 6  # year + 5 DOY features
    _, z_nan, y_nan = ds_nan[0]
    assert torch.isnan(z_nan).all() and torch.isnan(y_nan).all()


# ---------------------------------------------------------------------------
# 3. CordexReaderV2, Run Selection, Ensemble One-Hot & Temporal Pairs
# ---------------------------------------------------------------------------

def test_cordex_discovery_run_selection_and_one_hot_schemes():
    """CordexReaderV2 discovers 2 RCM-GCM runs, supports run selection & all one-hot schemes."""
    cfg = load_config_v2(str(CONFIG_DIR / "config_dummy_cordex.yaml"))
    gcm_list, rcm_list, gcm_dict, rcm_dict = get_rcm_gcm_combinations(cfg.data.cordex.root)
    assert len(gcm_list) == len(rcm_list) == 2
    assert set(gcm_dict.keys()) == {"CNRM-CM5", "MPI-ESM-LR"}
    assert set(rcm_dict.keys()) == {"ALADIN63", "CCLM4-8-17"}

    # Default config: 2 runs * 20 days = 40 train samples, 2 runs * 6 days = 12 valid samples,
    # asymmetric variables_lr=["pr"] (1 var -> 64) vs variables=["tas", "pr"] (2 vars),
    # scheme="gcm+rcm" -> one_hot_dim = 2 + 2 = 4.
    train_loader, val_loader = get_data_v2(cfg, shuffle=False, validation_size=0.0)
    assert len(train_loader.dataset) == 40
    assert val_loader is not None and len(val_loader.dataset) == 12

    lr_dims, n_time, one_hot_dim = get_preproc_input_dims_v2(train_loader)
    assert lr_dims == [LR_PIXELS]  # only 'pr' in variables_lr
    assert n_time == 5
    assert one_hot_dim == 4

    x, z, y = next(iter(train_loader))
    assert x.shape == (8, LR_PIXELS + 5 + 4)
    assert z.shape == (8, 2, (HR_SIDE // 4) ** 2)
    assert y.shape == (8, 2, (HR_SIDE // 2) ** 2)
    assert torch.isfinite(x).all() and torch.isfinite(z).all() and torch.isfinite(y).all()

    # Check one-hot vectors differ between run 0 (idx 0) and run 1 (idx 20)
    ds = train_loader.dataset
    oh_run0 = ds[0][0][-4:]
    oh_run1 = ds[20][0][-4:]
    assert oh_run0.sum().item() == pytest.approx(2.0)  # 1 GCM + 1 RCM active
    assert oh_run1.sum().item() == pytest.approx(2.0)
    assert not torch.allclose(oh_run0, oh_run1)

    # Test scheme="gcm", scheme="rcm", and disabled
    for enabled, scheme, expected_dim in [(True, "gcm", 2), (True, "rcm", 2), (False, "gcm+rcm", 0)]:
        cfg_s = deepcopy(cfg)
        cfg_s.data.ensemble_encoding = {"enabled": enabled, "scheme": scheme}
        ds_s = build_dataset_v2(cfg_s, split="train")
        _, _, oh_dim = get_preproc_input_dims_v2(ds_s)
        assert oh_dim == expected_dim

    # Test explicit run selection & run_indices override
    cfg_exp = deepcopy(cfg)
    cfg_exp.data.runs.selection = "explicit"
    cfg_exp.data.runs.indices = [1]
    ds_exp = build_dataset_v2(cfg_exp, split="train")
    assert len(ds_exp) == 20
    assert torch.allclose(ds_exp[0][0], ds[20][0])

    cfg_override = deepcopy(cfg)
    cfg_override.data.run_indices = [0]
    ds_override = build_dataset_v2(cfg_override, split="train")
    assert len(ds_override) == 20
    assert torch.allclose(ds_override[0][0], ds[0][0])


def test_cordex_temporal_timepairs_do_not_cross_run_boundaries():
    """return_timepair=True yields N-1 pairs per run (2*19=38) and never pairs across runs."""
    cfg = load_config_v2(str(CONFIG_DIR / "config_dummy_cordex.yaml"))
    ds_static = build_dataset_v2(cfg, split="train", temporal=False)
    ds_temp = build_dataset_v2(cfg, split="train", temporal=True)

    assert len(ds_static) == 40
    assert len(ds_temp) == 38  # 19 pairs from run 0 + 19 pairs from run 1

    # Within run 0: item 18 is (t=18, t=19)
    x_prev_18, _, y_prev_18, x_curr_18, _, y_curr_18 = ds_temp[18]
    assert torch.allclose(x_prev_18, ds_static[18][0])
    assert torch.allclose(x_curr_18, ds_static[19][0])
    assert torch.allclose(y_curr_18, ds_static[19][2])

    # Boundary at idx 19 must start run 1 at (t=0 of run 1, t=1 of run 1), NOT (run0_t19, run1_t0)!
    x_prev_19, _, _, x_curr_19, _, _ = ds_temp[19]
    assert torch.allclose(x_prev_19, ds_static[20][0])
    assert torch.allclose(x_curr_19, ds_static[21][0])


def test_cordex_lr_only_inference():
    """CordexReaderV2 supports LR-only inference without HR files via LR time extraction."""
    cfg = load_config_v2(str(CONFIG_DIR / "config_dummy_cordex.yaml"))
    cfg.inference.data_modes.inference.default.folder_lr = "inference"
    cfg.inference.data_modes.inference.default.file_suffix = "_infer-period"

    inf_loader = get_inference_data_v2(cfg, split="inference", with_targets=False)
    # 2 runs * 5 inference timesteps = 10
    assert len(inf_loader.dataset) == 10
    xb, zb, yb = next(iter(inf_loader))
    assert xb.shape == (8, LR_PIXELS + 5 + 4)
    assert torch.isfinite(xb).all()
    assert torch.all(zb == 0.0) and torch.all(yb == 0.0)


# ---------------------------------------------------------------------------
# 4. Normalization & Unnormalisation Round-Trip tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "norm_method,use_sqrt_pr,post_gaussian,post_logit",
    [
        ("none", False, False, False),
        ("primitive", False, False, False),
        ("primitive", True, False, False),
        ("normalise_scalar", False, False, False),
        ("normalise_scalar", True, False, False),
        ("normalise_pw", False, False, False),
        ("normalise_pw", True, False, False),
        ("uniform", False, False, False),
        ("uniform", False, True, False),
        ("uniform", True, False, True),
    ],
)
def test_normalization_and_unnormalise_roundtrip(
    norm_method: str,
    use_sqrt_pr: bool,
    post_gaussian: bool,
    post_logit: bool,
):
    """Verify `PreprocessorV2.process_hr` + `utils.unnormalise` round-trips back to physical units."""
    cfg = load_config_v2(str(CONFIG_DIR / "config_dummy_cordex.yaml"))
    cfg.data.train.folder_hr = "train"
    cfg.data.hr_var_suffix_by_var = {}
    cfg.data.kernel_size_hr = 1  # full 32x32 HR resolution for exact unnormalise check

    prep = cfg.data.preprocessing
    prep.use_pre_normalized_lr = False
    prep.use_pre_normalized_hr = False
    prep.norm_method_input = "primitive"
    prep.norm_method_output = norm_method
    prep.sqrt_transform_out = {"pr": use_sqrt_pr}
    prep.post_transform.gaussian = post_gaussian
    prep.post_transform.logit = post_logit
    prep.normal_transform = post_gaussian
    prep.logit_transform = post_logit

    ds = build_dataset_v2(cfg, split="train")
    _, _, y_all = next(iter(torch.utils.data.DataLoader(ds, batch_size=20, shuffle=False)))
    assert torch.isfinite(y_all).all(), f"Non-finite values for norm_method={norm_method}"

    # Load ground-truth run-0 HR NetCDF, flip latitude, and unit-correct for comparison
    raw_dir = DUMMY_DATA_DIR / "cordex_ensemble" / "train"
    gcm_list, rcm_list, _, _ = get_rcm_gcm_combinations(cfg.data.cordex.root)
    rcm0, gcm0 = rcm_list[0], gcm_list[0]

    for var_idx, var in enumerate(cfg.data.variables):
        fp = raw_dir / f"{var}_day_EUR-11_{rcm0}_{gcm0}_r1i1p1_rcp85_ALPS_cordexgrid_train-period.nc"
        with xr.open_dataset(fp) as src:
            expected = torch.flip(torch.from_numpy(src[var].values).float(), dims=[1])
            expected = correct_units(expected, var)

        y_var_norm = y_all[:, var_idx, :]  # (20, 1024)
        recovered = unnormalise(
            y_var_norm,
            var=var,
            mode="hr",
            s1=HR_SIDE,
            s2=HR_SIDE,
            cfg=prep,
        )
        assert recovered.shape == (20, HR_SIDE, HR_SIDE)
        if norm_method == "uniform":
            # Empirical quantile interpolation across 2 runs has small boundary/interpolation error
            mae = torch.mean(torch.abs(recovered - expected)).item()
            max_span = (expected.max() - expected.min()).item() + 1e-6
            assert mae / max_span < 0.05, f"Uniform round-trip relative MAE too large for {var}: {mae / max_span:.4f}"
        else:
            assert torch.allclose(recovered, expected, rtol=1e-4, atol=1e-4), (
                f"Round-trip mismatch for {var} with {norm_method} (sqrt={use_sqrt_pr})"
            )


def test_prenormalized_uniform_matches_on_the_fly_uniform():
    """Pre-normalized HR files (`use_pre_normalized_hr=True`) match on-the-fly `uniform` normalization."""
    cfg_pre = load_config_v2(str(CONFIG_DIR / "config_dummy_cordex.yaml"))
    cfg_pre.data.kernel_size_hr = 1

    cfg_fly = deepcopy(cfg_pre)
    cfg_fly.data.train.folder_hr = "train"
    cfg_fly.data.hr_var_suffix_by_var = {}
    cfg_fly.data.preprocessing.use_pre_normalized_hr = False

    ds_pre = build_dataset_v2(cfg_pre, split="train")
    ds_fly = build_dataset_v2(cfg_fly, split="train")

    for idx in (0, 10, 25):
        _, _, y_pre = ds_pre[idx]
        _, _, y_fly = ds_fly[idx]
        assert torch.allclose(y_pre, y_fly, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Standalone CLI runner
# ---------------------------------------------------------------------------

def _run_standalone() -> int:
    print(f"Ensuring dummy data exists in {DUMMY_DATA_DIR} ...")
    create_all_dummy_data(era5_dir=DEFAULT_ERA5_DIR, out_dir=DUMMY_DATA_DIR)

    plain_tests = [
        test_single_pair_combined_and_per_var_equivalence,
        test_single_pair_mode_override_and_lr_only_inference,
        test_length_mismatch_between_lr_and_hr_raises,
        test_pattern_multifile_glob_concat_and_validation_folder,
        test_pattern_inference_inheritance_submodes_and_lr_only,
        test_cordex_discovery_run_selection_and_one_hot_schemes,
        test_cordex_temporal_timepairs_do_not_cross_run_boundaries,
        test_cordex_lr_only_inference,
        test_prenormalized_uniform_matches_on_the_fly_uniform,
    ]
    param_cases = [
        ("none", False, False, False),
        ("primitive", False, False, False),
        ("primitive", True, False, False),
        ("normalise_scalar", False, False, False),
        ("normalise_scalar", True, False, False),
        ("normalise_pw", False, False, False),
        ("normalise_pw", True, False, False),
        ("uniform", False, False, False),
        ("uniform", False, True, False),
        ("uniform", True, False, True),
    ]

    passed = 0
    failed = 0

    for fn in plain_tests:
        try:
            fn()
            print(f"  [PASS] {fn.__name__}")
            passed += 1
        except Exception:
            print(f"  [FAIL] {fn.__name__}")
            traceback.print_exc()
            failed += 1

    for args in param_cases:
        label = f"test_normalization_and_unnormalise_roundtrip{args}"
        try:
            test_normalization_and_unnormalise_roundtrip(*args)
            print(f"  [PASS] {label}")
            passed += 1
        except Exception:
            print(f"  [FAIL] {label}")
            traceback.print_exc()
            failed += 1

    print(f"\nSummary: {passed} passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
