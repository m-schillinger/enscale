"""
Create miniature ERA5-derived NetCDF test datasets and normalization stats
for exercising all `data_v2.py` dataloading backends and preprocessing modes.

Usage:
    python tests/create_dummy_data.py
    python tests/create_dummy_data.py --era5-dir /path/to/era5 --out-dir /path/to/out
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np
import torch
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compute_norm_stats_general import (  # noqa: E402
    compute_pixelwise_stats,
    compute_scalar_stats,
    compute_uniform_ecdf_matrix,
    save_artifact,
    stats_file_name,
)
from compute_uniform_prenorm_data import normalize_to_uniform, write_netcdf_like  # noqa: E402
from utils import correct_units  # noqa: E402


DEFAULT_ERA5_DIR = Path("/r/scratch/users/mschillinger/data/downscaling/era5-alps")
DEFAULT_OUT_DIR = Path("/r/scratch/users/mschillinger/projects/enscale_codebase/data")

# Spatial crop & pooling parameters:
# HR is 32x32, LR is 8x8 (4x4 spatial average pooling).
HR_LAT_SLICE = slice(14, 46)  # 32 grid points out of 62
HR_LON_SLICE = slice(32, 64)  # 32 grid points out of 96
LR_POOL_FACTOR = 4            # 32x32 -> 8x8

# Time windows (train spans 2020-02-29 leap day across p1/p2 split):
TRAIN_SLICE = slice("2020-02-20", "2020-03-10")   # 20 days (includes Feb 29!)
VALID_SLICE = slice("2020-06-01", "2020-06-06")   # 6 days
TEST_INTERP_SLICE = slice("2020-07-01", "2020-07-06")  # 6 days
TEST_EXTRAP_SLICE = slice("2020-12-01", "2020-12-06")  # 6 days
INFER_SLICE = slice("2021-01-01", "2021-01-05")        # 5 days

# Synthetic CORDEX RCM-GCM combinations matching utils.get_rcm_gcm_combinations regex:
# tas_day_EUR-11_([\w-]+)_([\w-]+)_r1i1p1_rcp85_ALPS_cordexgrid_train-period.nc
CORDEX_RUNS: Tuple[Tuple[str, str, Dict[str, Tuple[float, float]], Dict[str, Tuple[float, float]]], ...] = (
    # (rcm, gcm, lr_scale_offset_by_var, hr_scale_offset_by_var)
    (
        "ALADIN63",
        "MPI-ESM-LR",
        {"tas": (1.00, 0.0), "pr": (1.00, 0.0)},
        {"tas": (1.00, 0.0), "pr": (1.00, 0.0)},
    ),
    (
        "CCLM4-8-17",
        "CNRM-CM5",
        {"tas": (1.01, 1.5), "pr": (1.15, 1e-5)},
        {"tas": (1.005, 0.8), "pr": (1.08, 0.0)},
    ),
)


def _open_era5_hr_slice(
    era5_dir: Path,
    time_slice: slice,
) -> Dict[str, xr.DataArray]:
    """Load cropped 32x32 ERA5 slices renamed to ('tas', 'pr') in raw physical units."""
    tas_path = era5_dir / "2t_day_era5_alps.nc"
    pr_path = era5_dir / "tp_day_era5_alps.nc"

    with xr.open_dataset(tas_path) as ds_t:
        da_tas = (
            ds_t["2t"]
            .sel(time=time_slice)
            .isel(lat=HR_LAT_SLICE, lon=HR_LON_SLICE)
            .load()
            .astype(np.float32)
        )
        da_tas.name = "tas"

    with xr.open_dataset(pr_path) as ds_p:
        da_pr = (
            ds_p["tp"]
            .sel(time=time_slice)
            .isel(lat=HR_LAT_SLICE, lon=HR_LON_SLICE)
            .load()
            .astype(np.float32)
        )
        # Clamp tiny float roundoff below 0 so sqrt transforms never see negatives.
        da_pr.values = np.clip(da_pr.values, a_min=0.0, a_max=None)
        # Align daily timestamps (tp is centered ~12:29:59 vs 2t at 11:30:00) so combined datasets share one time axis.
        da_pr = da_pr.assign_coords(time=da_tas["time"].values)
        da_pr.name = "pr"

    return {"tas": da_tas, "pr": da_pr}


def _avg_pool_da(da_hr: xr.DataArray, factor: int = LR_POOL_FACTOR) -> xr.DataArray:
    """Coarsen HR DataArray (time, lat, lon) via 2D spatial average pooling."""
    vals = torch.from_numpy(da_hr.values).float().unsqueeze(1)
    pooled = torch.nn.functional.avg_pool2d(vals, kernel_size=factor, stride=factor).squeeze(1).numpy()

    lat_vals = da_hr["lat"].values.reshape(-1, factor).mean(axis=1)
    lon_vals = da_hr["lon"].values.reshape(-1, factor).mean(axis=1)

    return xr.DataArray(
        pooled.astype(np.float32),
        dims=("time", "lat", "lon"),
        coords={"time": da_hr["time"], "lat": lat_vals, "lon": lon_vals},
        name=da_hr.name,
        attrs=dict(da_hr.attrs),
    )


def _perturb_da(da: xr.DataArray, scale: float, offset: float, clamp_nonneg: bool = False) -> xr.DataArray:
    out = da.copy(deep=True)
    vals = out.values * np.float32(scale) + np.float32(offset)
    if clamp_nonneg:
        vals = np.clip(vals, a_min=0.0, a_max=None)
    out.values = vals.astype(np.float32)
    return out


def _save_nc(arrays: Dict[str, xr.DataArray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(arrays)
    try:
        ds.to_netcdf(path)
    except AttributeError:
        ds.to_netcdf(path, format="NETCDF3_64BIT")


def build_single_pair_files(
    out_dir: Path,
    hr_train: Dict[str, xr.DataArray],
    lr_train: Dict[str, xr.DataArray],
    hr_test: Dict[str, xr.DataArray],
    lr_test: Dict[str, xr.DataArray],
    lr_infer: Dict[str, xr.DataArray],
    hr_valid: Dict[str, xr.DataArray],
) -> None:
    sp_dir = out_dir / "single_pair"
    # Option A: combined multi-variable NetCDF files
    _save_nc(lr_train, sp_dir / "combined_lr.nc")
    _save_nc(hr_train, sp_dir / "combined_hr.nc")

    # Option B: per-variable NetCDF files
    for var in ("tas", "pr"):
        _save_nc({var: lr_train[var]}, sp_dir / f"{var}_lr.nc")
        _save_nc({var: hr_train[var]}, sp_dir / f"{var}_hr.nc")

    # Mode-override test files
    _save_nc(lr_test, sp_dir / "test_combined_lr.nc")
    _save_nc(hr_test, sp_dir / "test_combined_hr.nc")

    # LR-only inference file (5 timesteps, no HR counterpart needed)
    _save_nc(lr_infer, sp_dir / "inference_only_lr.nc")

    # Intentionally mismatched HR length file (6 steps vs 20 LR steps) for negative tests
    _save_nc(hr_valid, sp_dir / "mismatched_length_hr.nc")


def build_pattern_files(
    out_dir: Path,
    hr_train: Dict[str, xr.DataArray],
    lr_train: Dict[str, xr.DataArray],
    hr_valid: Dict[str, xr.DataArray],
    lr_valid: Dict[str, xr.DataArray],
    hr_interp: Dict[str, xr.DataArray],
    lr_interp: Dict[str, xr.DataArray],
    hr_extrap: Dict[str, xr.DataArray],
    lr_extrap: Dict[str, xr.DataArray],
    lr_infer: Dict[str, xr.DataArray],
) -> None:
    pat_dir = out_dir / "pattern"

    # Train split into two 10-day period files (_p1, _p2) for glob multi-file concat tests
    for var in ("tas", "pr"):
        _save_nc({var: lr_train[var].isel(time=slice(0, 10))}, pat_dir / "train" / f"{var}_lr_p1.nc")
        _save_nc({var: lr_train[var].isel(time=slice(10, 20))}, pat_dir / "train" / f"{var}_lr_p2.nc")
        _save_nc({var: hr_train[var].isel(time=slice(0, 10))}, pat_dir / "train" / f"{var}_hr_p1.nc")
        _save_nc({var: hr_train[var].isel(time=slice(10, 20))}, pat_dir / "train" / f"{var}_hr_p2.nc")

        # Validation single-file per variable
        _save_nc({var: lr_valid[var]}, pat_dir / "valid" / f"{var}_lr.nc")
        _save_nc({var: hr_valid[var]}, pat_dir / "valid" / f"{var}_hr.nc")

        # Test default + submodes (interpolation / extrapolation with file_suffix)
        _save_nc({var: lr_interp[var]}, pat_dir / "test" / "default" / f"{var}_lr.nc")
        _save_nc({var: hr_interp[var]}, pat_dir / "test" / "default" / f"{var}_hr.nc")

        _save_nc({var: lr_interp[var]}, pat_dir / "test" / "interpolation" / f"{var}_lr_2030-2039.nc")
        _save_nc({var: hr_interp[var]}, pat_dir / "test" / "interpolation" / f"{var}_hr_2030-2039.nc")

        _save_nc({var: lr_extrap[var]}, pat_dir / "test" / "extrapolation" / f"{var}_lr_2090-2099.nc")
        _save_nc({var: hr_extrap[var]}, pat_dir / "test" / "extrapolation" / f"{var}_hr_2090-2099.nc")

        # Pure LR-only inference submode (no HR files in folder!)
        _save_nc({var: lr_infer[var]}, pat_dir / "inference" / "new_region_a" / f"{var}_lr.nc")


def build_cordex_and_norm_stats(
    out_dir: Path,
    hr_train: Dict[str, xr.DataArray],
    lr_train: Dict[str, xr.DataArray],
    hr_valid: Dict[str, xr.DataArray],
    lr_valid: Dict[str, xr.DataArray],
    hr_interp: Dict[str, xr.DataArray],
    lr_interp: Dict[str, xr.DataArray],
    lr_infer: Dict[str, xr.DataArray],
) -> None:
    cordex_dir = out_dir / "cordex_ensemble"
    stats_dir = out_dir / "norm_stats"

    hr_train_tensors: Dict[str, list] = {"tas": [], "pr": []}
    lr_train_tensors: Dict[str, list] = {"tas": [], "pr": []}

    written_gcms_by_split: Dict[str, set] = {"train": set(), "valid": set(), "test": set(), "infer": set()}

    for rcm, gcm, lr_pert, hr_pert in CORDEX_RUNS:
        for var in ("tas", "pr"):
            clamp = var == "pr"
            lr_s, lr_o = lr_pert[var]
            hr_s, hr_o = hr_pert[var]

            # --- Train ---
            da_hr_tr = _perturb_da(hr_train[var], hr_s, hr_o, clamp_nonneg=clamp)
            hr_name_tr = f"{var}_day_EUR-11_{rcm}_{gcm}_r1i1p1_rcp85_ALPS_cordexgrid_train-period.nc"
            _save_nc({var: da_hr_tr}, cordex_dir / "train" / hr_name_tr)

            t_hr = torch.flip(torch.from_numpy(da_hr_tr.values).float(), dims=[1])
            t_hr = correct_units(t_hr, var)
            hr_train_tensors[var].append(t_hr)

            if (gcm, var) not in written_gcms_by_split["train"]:
                da_lr_tr = _perturb_da(lr_train[var], lr_s, lr_o, clamp_nonneg=clamp)
                lr_name_tr = f"{var}_day_{gcm}_r1i1p1_rcp85_EUROPE_g025_train-period.nc"
                _save_nc({var: da_lr_tr}, cordex_dir / "train" / lr_name_tr)
                written_gcms_by_split["train"].add((gcm, var))

                t_lr = torch.flip(torch.from_numpy(da_lr_tr.values).float(), dims=[1])
                t_lr = correct_units(t_lr, var)
                lr_train_tensors[var].append(t_lr)

            # --- Valid ---
            da_hr_va = _perturb_da(hr_valid[var], hr_s, hr_o, clamp_nonneg=clamp)
            hr_name_va = f"{var}_day_EUR-11_{rcm}_{gcm}_r1i1p1_rcp85_ALPS_cordexgrid_valid-period.nc"
            _save_nc({var: da_hr_va}, cordex_dir / "valid" / hr_name_va)

            if (gcm, var) not in written_gcms_by_split["valid"]:
                da_lr_va = _perturb_da(lr_valid[var], lr_s, lr_o, clamp_nonneg=clamp)
                lr_name_va = f"{var}_day_{gcm}_r1i1p1_rcp85_EUROPE_g025_valid-period.nc"
                _save_nc({var: da_lr_va}, cordex_dir / "valid" / lr_name_va)
                written_gcms_by_split["valid"].add((gcm, var))

            # --- Test interpolation ---
            da_hr_te = _perturb_da(hr_interp[var], hr_s, hr_o, clamp_nonneg=clamp)
            hr_name_te = f"{var}_day_EUR-11_{rcm}_{gcm}_r1i1p1_rcp85_ALPS_cordexgrid_2030-2039.nc"
            _save_nc({var: da_hr_te}, cordex_dir / "test" / "interpolation" / hr_name_te)

            if (gcm, var) not in written_gcms_by_split["test"]:
                da_lr_te = _perturb_da(lr_interp[var], lr_s, lr_o, clamp_nonneg=clamp)
                lr_name_te = f"{var}_day_{gcm}_r1i1p1_rcp85_EUROPE_g025_2030-2039.nc"
                _save_nc({var: da_lr_te}, cordex_dir / "test" / "interpolation" / lr_name_te)
                written_gcms_by_split["test"].add((gcm, var))

            # --- LR-only CORDEX inference ---
            if (gcm, var) not in written_gcms_by_split["infer"]:
                da_lr_inf = _perturb_da(lr_infer[var], lr_s, lr_o, clamp_nonneg=clamp)
                lr_name_inf = f"{var}_day_{gcm}_r1i1p1_rcp85_EUROPE_g025_infer-period.nc"
                _save_nc({var: da_lr_inf}, cordex_dir / "inference" / lr_name_inf)
                written_gcms_by_split["infer"].add((gcm, var))

    # --- Compute & save normalization stats (.pt) ---
    ecdf_by_var: Dict[str, torch.Tensor] = {}
    subsample_n = 40  # 2 runs * 20 steps = 40 samples
    for var in ("tas", "pr"):
        sqrt_variants = [False, True] if var == "pr" else [False]
        hr_all = torch.cat(hr_train_tensors[var], dim=0)
        lr_all = torch.cat(lr_train_tensors[var], dim=0)

        for use_sqrt in sqrt_variants:
            sqrt_tag = "_sqrt" if use_sqrt else ""
            hr_cur = torch.sqrt(hr_all) if use_sqrt else hr_all
            lr_cur = torch.sqrt(lr_all) if use_sqrt else lr_all

            # LR scalar & pixelwise
            save_artifact(
                compute_scalar_stats(lr_cur),
                stats_dir,
                stats_file_name("lr", "normalise_scalar", var, sqrt_tag),
            )
            save_artifact(
                compute_pixelwise_stats(lr_cur),
                stats_dir,
                stats_file_name("lr", "normalise_pw", var, sqrt_tag),
            )

            # HR scalar, pixelwise & uniform ECDF
            save_artifact(
                compute_scalar_stats(hr_cur),
                stats_dir,
                stats_file_name("hr", "normalise_scalar", var, sqrt_tag),
            )
            save_artifact(
                compute_pixelwise_stats(hr_cur),
                stats_dir,
                stats_file_name("hr", "normalise_pw", var, sqrt_tag),
            )
            ecdf = compute_uniform_ecdf_matrix(hr_cur, subsample_size=subsample_n, seed=42)
            save_artifact(
                ecdf,
                stats_dir,
                stats_file_name("hr", "uniform", var, sqrt_tag, subsample_size=ecdf.shape[0]),
            )
            if not use_sqrt:
                ecdf_by_var[var] = ecdf

    # --- Write pre-normalized uniform HR files (cordex_ensemble/{train_norm_unif,valid_norm_unif}/*_unif.nc) ---
    # Note: PreprocessorV2 flips latitude on load even when use_pre_normalized_hr=True,
    # so we flip back before saving NetCDF so that flip_latitude=True restores orientation.
    for raw_folder, unif_folder, period_suffix in (
        ("train", "train_norm_unif", "_train-period"),
        ("valid", "valid_norm_unif", "_valid-period"),
    ):
        out_unif_dir = cordex_dir / unif_folder
        out_unif_dir.mkdir(parents=True, exist_ok=True)
        for rcm, gcm, _, _ in CORDEX_RUNS:
            for var in ("tas", "pr"):
                raw_fp = cordex_dir / raw_folder / f"{var}_day_EUR-11_{rcm}_{gcm}_r1i1p1_rcp85_ALPS_cordexgrid{period_suffix}.nc"
                with xr.open_dataset(raw_fp) as src_ds:
                    t_flipped = torch.flip(torch.from_numpy(src_ds[var].values).float(), dims=[1])
                    t_flipped = correct_units(t_flipped, var)
                    unif_flipped = normalize_to_uniform(
                        data=t_flipped,
                        ecdf_matrix=ecdf_by_var[var],
                        zero_mode="constant",
                        seed=42,
                    )
                    # Flip back to original NetCDF latitude order so PreprocessorV2._maybe_flip_latitude aligns it.
                    unif_nc_order = torch.flip(unif_flipped, dims=[1]).numpy()
                    out_fp = out_unif_dir / f"{var}_day_EUR-11_{rcm}_{gcm}_r1i1p1_rcp85_ALPS_cordexgrid{period_suffix}_unif.nc"
                    write_netcdf_like(src_ds, var, unif_nc_order, out_fp)


def create_all_dummy_data(era5_dir: Path = DEFAULT_ERA5_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> Path:
    era5_dir = Path(era5_dir)
    out_dir = Path(out_dir)

    if not (era5_dir / "2t_day_era5_alps.nc").exists():
        raise FileNotFoundError(f"Missing ERA5 temperature file in {era5_dir}")
    if not (era5_dir / "tp_day_era5_alps.nc").exists():
        raise FileNotFoundError(f"Missing ERA5 precipitation file in {era5_dir}")

    hr_train = _open_era5_hr_slice(era5_dir, TRAIN_SLICE)
    hr_valid = _open_era5_hr_slice(era5_dir, VALID_SLICE)
    hr_interp = _open_era5_hr_slice(era5_dir, TEST_INTERP_SLICE)
    hr_extrap = _open_era5_hr_slice(era5_dir, TEST_EXTRAP_SLICE)
    hr_infer = _open_era5_hr_slice(era5_dir, INFER_SLICE)

    lr_train = {k: _avg_pool_da(v) for k, v in hr_train.items()}
    lr_valid = {k: _avg_pool_da(v) for k, v in hr_valid.items()}
    lr_interp = {k: _avg_pool_da(v) for k, v in hr_interp.items()}
    lr_extrap = {k: _avg_pool_da(v) for k, v in hr_extrap.items()}
    lr_infer = {k: _avg_pool_da(v) for k, v in hr_infer.items()}

    build_single_pair_files(
        out_dir=out_dir,
        hr_train=hr_train,
        lr_train=lr_train,
        hr_test=hr_interp,
        lr_test=lr_interp,
        lr_infer=lr_infer,
        hr_valid=hr_valid,
    )
    build_pattern_files(
        out_dir=out_dir,
        hr_train=hr_train,
        lr_train=lr_train,
        hr_valid=hr_valid,
        lr_valid=lr_valid,
        hr_interp=hr_interp,
        lr_interp=lr_interp,
        hr_extrap=hr_extrap,
        lr_extrap=lr_extrap,
        lr_infer=lr_infer,
    )
    build_cordex_and_norm_stats(
        out_dir=out_dir,
        hr_train=hr_train,
        lr_train=lr_train,
        hr_valid=hr_valid,
        lr_valid=lr_valid,
        hr_interp=hr_interp,
        lr_interp=lr_interp,
        lr_infer=lr_infer,
    )

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Create miniature ERA5-based dummy NetCDF datasets and norm stats.")
    parser.add_argument("--era5-dir", type=Path, default=DEFAULT_ERA5_DIR, help="Directory with ERA5 Alps NetCDF files")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for dummy test datasets")
    args = parser.parse_args()

    out = create_all_dummy_data(era5_dir=args.era5_dir, out_dir=args.out_dir)
    nc_files = sorted(out.rglob("*.nc"))
    pt_files = sorted(out.rglob("*.pt"))
    total_bytes = sum(p.stat().st_size for p in nc_files + pt_files)
    print(f"Created {len(nc_files)} NetCDF files and {len(pt_files)} .pt stat files in {out} ({total_bytes / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
