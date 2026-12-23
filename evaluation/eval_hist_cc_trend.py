#!/usr/bin/env python3

import argparse
import json
import os
import pdb
import sys
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from utils import get_rcm_gcm_combinations, load_data


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "-" for ch in str(value))


def _parse_pairs_arg(pairs_arg: str) -> List[Tuple[str, str]]:
    """Parse --pairs argument of format: GCM1:RCM1,GCM2:RCM2"""
    parsed = []
    for token in pairs_arg.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(
                f"Invalid pair token '{token}'. Expected format 'GCM:RCM' (comma-separated)."
            )
        gcm, rcm = token.split(":", 1)
        parsed.append((gcm.strip(), rcm.strip()))
    if not parsed:
        raise ValueError("No valid pairs found in --pairs argument.")
    return parsed


def _select_pairs(
    all_gcm_list: Sequence[str],
    all_rcm_list: Sequence[str],
    pair_tokens: str = None,
    gcm_filter: str = None,
    rcm_filter: str = None,
    limit_pairs: int = None,
) -> List[Tuple[str, str]]:
    all_pairs = list(dict.fromkeys(zip(all_gcm_list, all_rcm_list)))

    if pair_tokens is not None:
        wanted = _parse_pairs_arg(pair_tokens)
        missing = [pair for pair in wanted if pair not in all_pairs]
        if missing:
            raise ValueError(f"Requested pairs not found in dataset metadata: {missing}")
        selected = wanted
    else:
        selected = []
        for gcm, rcm in all_pairs:
            if gcm_filter is not None and gcm != gcm_filter:
                continue
            if rcm_filter is not None and rcm != rcm_filter:
                continue
            selected.append((gcm, rcm))

    if limit_pairs is not None:
        selected = selected[:limit_pairs]

    if not selected:
        raise ValueError("No GCM/RCM pairs selected. Check --gcm / --rcm / --pairs filters.")

    return selected


def _load_pooled_data_for_mode(
    pairs: Sequence[Tuple[str, str]],
    variables: Sequence[str],
    mode: str,
    run_id: str,
    methods: Sequence[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]]]:
    """Load and pool data over selected pairs by concatenating along time axis."""
    needs_diffusion = any(method.startswith("corrdiff") for method in methods)
    needs_gan = any(method == "gan" for method in methods)
    needs_benchmarks = any(method in {"analogues", "nn_det_per_variable", "idr"} for method in methods)

    true_chunks = {var: [] for var in variables}
    gen_chunks = {method: {var: [] for var in variables} for method in methods}

    for gcm, rcm in pairs:
        true_data, gen_data = load_data(
            gcm=gcm,
            rcm=rcm,
            variables=list(variables),
            mode=mode,
            run_ids=[run_id],
            load_benchmarks=needs_benchmarks,
            load_gan=needs_gan,
            load_diffusion=needs_diffusion,
        )

        for var in variables:
            true_chunks[var].append(true_data[var])

        for method in methods:
            lookup_method = run_id if method == run_id else method
            if lookup_method not in gen_data:
                available = sorted(list(gen_data.keys()))
                raise ValueError(
                    f"Method '{method}' not available for {gcm}/{rcm}. Available: {available}"
                )
            for var in variables:
                gen_chunks[method][var].append(gen_data[lookup_method][var])

    true_pooled = {
        var: np.concatenate(true_chunks[var], axis=0) for var in variables
    }
    gen_pooled = {
        method: {
            var: np.concatenate(gen_chunks[method][var], axis=0) for var in variables
        }
        for method in methods
    }

    return true_pooled, gen_pooled

def _load_pair_data_for_mode(
    gcm: str,
    rcm: str,
    variables: Sequence[str],
    mode: str,
    run_id: str,
    methods: Sequence[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, np.ndarray]]]:
    """Load a single GCM/RCM pair for one mode, returning method-keyed generated data."""
    needs_diffusion = any(method.startswith("corrdiff") for method in methods)
    needs_gan = any(method == "gan" for method in methods)
    needs_benchmarks = any(method in {"analogues", "nn_det_per_variable", "idr"} for method in methods)

    true_data, gen_data = load_data(
        gcm=gcm,
        rcm=rcm,
        variables=list(variables),
        mode=mode,
        run_ids=[run_id],
        load_benchmarks=needs_benchmarks,
        load_gan=needs_gan,
        load_diffusion=needs_diffusion,
    )

    # gen_by_method: Dict[str, Dict[str, np.ndarray]] = {}
    # for method in methods:
    #     lookup_method = run_id if method == run_id else method
    #     if lookup_method not in gen_data:
    #         available = sorted(list(gen_data.keys()))
    #         raise ValueError(
    #             f"Method '{method}' not available for {gcm}/{rcm}. Available: {available}"
    #         )
    #     gen_by_method[method] = gen_data[lookup_method]

    return true_data, gen_data


def _select_locations(h: int, w: int, n_locs: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    n_total_locs = h * w
    n_select = min(n_locs, n_total_locs)
    rng = np.random.default_rng(seed)
    selected_flat = rng.choice(n_total_locs, size=n_select, replace=False)
    selected_rows, selected_cols = np.unravel_index(selected_flat, (h, w))
    return selected_rows, selected_cols


def _slice_values_at_locations(arr: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        return arr[:, rows, cols].reshape(-1)
    if arr.ndim == 4:
        return arr[:, rows, cols, :].reshape(-1)
    raise ValueError(f"Unexpected array shape for location slicing: {arr.shape}")


def _estimate_fixed_bin_edges_from_first_pair(
    true_data: Dict[str, np.ndarray],
    gen_data: Dict[str, Dict[str, np.ndarray]],
    variables: Sequence[str],
    methods: Sequence[str],
    bins: int,
    buffer_ratio: Union[float, Sequence[float]] = 0.25,
) -> Dict[str, np.ndarray]:
    """
    Estimate per-variable fixed bin edges from first loaded pair.
    Adds a generous buffer to reduce clipping risk.
    
    Args:
        buffer_ratio: Single value applied to all variables, or sequence of values (one per variable).
    """
    # Normalize buffer_ratio to a dict
    if isinstance(buffer_ratio, (int, float)):
        buffer_dict = {var: buffer_ratio for var in variables}
    else:
        if len(buffer_ratio) != len(variables):
            raise ValueError(
                f"buffer_ratio sequence length ({len(buffer_ratio)}) "
                f"must match variables length ({len(variables)})"
            )
        buffer_dict = dict(zip(variables, buffer_ratio))
    
    edges = {}
    for var in variables:
        vmin = float(np.min(true_data[var]))
        vmax = float(np.max(true_data[var]))
        #pdb.set_trace()
        #for method in methods:
        #    arr = gen_data[method][var]
        #    vmin = min(vmin, float(np.min(arr)))
        #    vmax = max(vmax, float(np.max(arr)))

        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-8

        span = vmax - vmin
        pad = max(1e-8, buffer_dict[var] * span)
        if var == "pr" or var == "sfcWind":
            # can only be positive
            edges[var] = np.linspace(0, vmax + pad, bins + 1)
        else:
            edges[var] = np.linspace(vmin - pad, vmax + pad, bins + 1)

    return edges

def _flatten_generated(arr: np.ndarray) -> np.ndarray:
    """Flatten generated values across all non-spatial dimensions."""
    if arr.ndim == 4:
        return arr.reshape(-1)
    if arr.ndim == 3:
        return arr.reshape(-1)
    raise ValueError(f"Unexpected generated array shape: {arr.shape}")


def _normalize_quantiles(quantiles: Sequence[float] = None) -> List[float]:
    """Validate and normalize quantile levels to a sorted unique list in (0, 1)."""
    if quantiles is None:
        return [0.99]

    normalized = sorted({float(q) for q in quantiles})
    if not normalized:
        raise ValueError("At least one quantile must be provided.")

    for q in normalized:
        if not (0.0 < q < 1.0):
            raise ValueError(f"Quantiles must be strictly between 0 and 1. Invalid: {q}")

    return normalized


def _quantile_shift_col(quantile: float) -> str:
    """Return a stable column name for quantile shifts (e.g., q99_shift, q99p5_shift)."""
    pct = quantile * 100.0
    if np.isclose(pct, round(pct)):
        label = str(int(round(pct)))
    else:
        label = f"{pct:.6f}".rstrip("0").rstrip(".").replace(".", "p")
    return f"q{label}_shift"


def compute_pooled_histograms_paired_locations(
    true_pooled: Dict[str, np.ndarray],
    gen_pooled: Dict[str, Dict[str, np.ndarray]],
    variables: Sequence[str],
    method: str,
    n_locs: int,
    bins: int,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Compute pooled true-vs-generated histograms using identical random locations."""
    first_var = variables[0]
    h, w = true_pooled[first_var].shape[-2], true_pooled[first_var].shape[-1]
    n_total_locs = h * w
    n_select = min(n_locs, n_total_locs)

    rng = np.random.default_rng(seed)
    selected_flat = rng.choice(n_total_locs, size=n_select, replace=False)
    selected_rows, selected_cols = np.unravel_index(selected_flat, (h, w))

    rows = []
    npz_payload: Dict[str, np.ndarray] = {
        "selected_rows": selected_rows,
        "selected_cols": selected_cols,
    }

    for var in variables:
        true_sel = true_pooled[var][:, selected_rows, selected_cols]
        gen_arr = gen_pooled[method][var]

        if gen_arr.ndim == 4:
            gen_sel = gen_arr[:, selected_rows, selected_cols, :]
        elif gen_arr.ndim == 3:
            gen_sel = gen_arr[:, selected_rows, selected_cols]
        else:
            raise ValueError(f"Unexpected generated shape for {method}/{var}: {gen_arr.shape}")

        true_vals = true_sel.reshape(-1)
        gen_vals = gen_sel.reshape(-1)

        vmin = min(np.min(true_vals), np.min(gen_vals))
        vmax = max(np.max(true_vals), np.max(gen_vals))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-8
        bin_edges = np.linspace(vmin, vmax, bins + 1)

        true_density, _ = np.histogram(true_vals, bins=bin_edges, density=True)
        gen_density, _ = np.histogram(gen_vals, bins=bin_edges, density=True)

        rows.append(
            pd.DataFrame(
                {
                    "variable": var,
                    "bin_left": bin_edges[:-1],
                    "bin_right": bin_edges[1:],
                    "true_density": true_density,
                    "generated_density": gen_density,
                }
            )
        )

        npz_payload[f"{var}__bin_edges"] = bin_edges
        npz_payload[f"{var}__true_density"] = true_density
        npz_payload[f"{var}__generated_density"] = gen_density

    return pd.concat(rows, ignore_index=True), npz_payload


def compute_pooled_climate_change_signal(
    true_inter: Dict[str, np.ndarray],
    gen_inter: Dict[str, Dict[str, np.ndarray]],
    true_extra: Dict[str, np.ndarray],
    gen_extra: Dict[str, Dict[str, np.ndarray]],
    variables: Sequence[str],
    methods: Sequence[str],
    quantiles: Sequence[float] = (0.99,),
) -> pd.DataFrame:
    """Compute pooled climate change signal as extrapolation - interpolation."""
    rows = []
    quantiles = _normalize_quantiles(quantiles)

    for var in variables:
        true_vals_inter = true_inter[var].reshape(-1)
        true_vals_extra = true_extra[var].reshape(-1)

        true_row = {
            "method": "true",
            "variable": var,
            "mean_shift": float(np.mean(true_vals_extra) - np.mean(true_vals_inter)),
        }
        for quantile in quantiles:
            true_row[_quantile_shift_col(quantile)] = float(
                np.quantile(true_vals_extra, quantile) - np.quantile(true_vals_inter, quantile)
            )
        rows.append(true_row)

        for method in methods:
            gen_vals_inter = _flatten_generated(gen_inter[method][var])
            gen_vals_extra = _flatten_generated(gen_extra[method][var])
            row = {
                "method": method,
                "variable": var,
                "mean_shift": float(np.mean(gen_vals_extra) - np.mean(gen_vals_inter)),
            }
            for quantile in quantiles:
                row[_quantile_shift_col(quantile)] = float(
                    np.quantile(gen_vals_extra, quantile) - np.quantile(gen_vals_inter, quantile)
                )
            rows.append(row)

    return pd.DataFrame(rows)


def _location_mean(arr: np.ndarray) -> np.ndarray:
    """Return per-location mean array with shape (H, W)."""
    if arr.ndim == 3:
        # [time, H, W]
        return np.mean(arr, axis=0)
    if arr.ndim == 4:
        # [time, H, W, sample]
        return np.mean(arr, axis=(0, 3))
    raise ValueError(f"Unexpected array shape for location mean: {arr.shape}")


def _location_quantile(arr: np.ndarray, quantile: float) -> np.ndarray:
    """Return per-location quantile array with shape (H, W)."""
    if arr.ndim == 3:
        # [time, H, W]
        return np.quantile(arr, quantile, axis=0)
    if arr.ndim == 4:
        # [time, H, W, sample]
        return np.quantile(arr, quantile, axis=(0, 3))
    raise ValueError(f"Unexpected array shape for location quantile: {arr.shape}")


def compute_climate_change_signal_per_location(
    true_inter: Dict[str, np.ndarray],
    gen_inter: Dict[str, Dict[str, np.ndarray]],
    true_extra: Dict[str, np.ndarray],
    gen_extra: Dict[str, Dict[str, np.ndarray]],
    variables: Sequence[str],
    methods: Sequence[str],
    quantiles: Sequence[float] = (0.99,),
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Compute climate change signal per grid location as extrapolation - interpolation."""
    rows = []
    quantiles = _normalize_quantiles(quantiles)
    npz_payload: Dict[str, np.ndarray] = {"quantiles": np.array(quantiles, dtype=float)}

    for var in variables:
        true_mean_inter = _location_mean(true_inter[var])
        true_mean_extra = _location_mean(true_extra[var])
        true_mean_shift = true_mean_extra - true_mean_inter

        h, w = true_mean_shift.shape
        row_idx, col_idx = np.indices((h, w))

        true_row = {
            "method": "true",
            "variable": var,
            "row": row_idx.reshape(-1),
            "col": col_idx.reshape(-1),
            "mean_shift": true_mean_shift.reshape(-1),
        }
        for quantile in quantiles:
            true_q_inter = _location_quantile(true_inter[var], quantile)
            true_q_extra = _location_quantile(true_extra[var], quantile)
            true_q_shift = true_q_extra - true_q_inter
            col_name = _quantile_shift_col(quantile)
            true_row[col_name] = true_q_shift.reshape(-1)
            npz_payload[f"true__{var}__{col_name}"] = true_q_shift

        rows.append(pd.DataFrame(true_row))

        npz_payload[f"true__{var}__mean_shift"] = true_mean_shift

        for method in methods:
            gen_mean_inter = _location_mean(gen_inter[method][var])
            gen_mean_extra = _location_mean(gen_extra[method][var])

            gen_mean_shift = gen_mean_extra - gen_mean_inter

            row = {
                "method": method,
                "variable": var,
                "row": row_idx.reshape(-1),
                "col": col_idx.reshape(-1),
                "mean_shift": gen_mean_shift.reshape(-1),
            }
            for quantile in quantiles:
                gen_q_inter = _location_quantile(gen_inter[method][var], quantile)
                gen_q_extra = _location_quantile(gen_extra[method][var], quantile)
                gen_q_shift = gen_q_extra - gen_q_inter
                col_name = _quantile_shift_col(quantile)
                row[col_name] = gen_q_shift.reshape(-1)
                npz_payload[f"{method}__{var}__{col_name}"] = gen_q_shift

            rows.append(pd.DataFrame(row))

            npz_payload[f"{method}__{var}__mean_shift"] = gen_mean_shift

    return pd.concat(rows, ignore_index=True), npz_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pooled evaluation: histograms (paired locations) + climate change signal."
    )
    default_benchmark_methods = ["analogues", "idr", "nn_det_per_variable"]
    parser.add_argument(
        "--data-path",
        default="/r/scratch/groups/nm/downscaling/cordex-ALPS-allyear",
        help="Root path used to discover available GCM/RCM combinations.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.path.dirname(__file__), "output_evals_review"),
        help="Directory where CSV/NPZ outputs are written.",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        default=["tas", "pr", "sfcWind", "rsds"],
        help="Variables to evaluate.",
    )
    parser.add_argument(
        "--run-id",
        default="maybritt_zeros-constant_dec-1e-3_onehot-no-gcm",
        help="Main generated method run_id to load from samples_multivariate.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Generated methods to evaluate (default: [run-id]). Example: --methods my_run corrdiff",
    )
    parser.add_argument(
        "--include-benchmarks",
        action="store_true",
        help="Include benchmark methods in addition to --methods / --run-id.",
    )
    parser.add_argument(
        "--benchmark-methods",
        nargs="+",
        default=default_benchmark_methods,
        help=(
            "Benchmark methods to include when --include-benchmarks is set "
            f"(default: {default_benchmark_methods})."
        ),
    )
    parser.add_argument(
        "--pairs",
        default=None,
        help="Explicit pairs in format GCM1:RCM1,GCM2:RCM2. Overrides --gcm/--rcm filters.",
    )
    parser.add_argument("--gcm", default=None, help="Optional GCM filter.")
    parser.add_argument("--rcm", default=None, help="Optional RCM filter.")
    parser.add_argument(
        "--limit-pairs",
        type=int,
        default=None,
        help="Optional cap on number of selected pairs.",
    )
    parser.add_argument(
        "--n-locs",
        type=int,
        default=10_000,
        help="Number of random locations used for paired-location histograms.",
    )
    parser.add_argument("--bins", type=int, default=100, help="Number of histogram bins.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for location selection.")
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.99,
        help="Single upper quantile level for climate shift (deprecated by --quantiles).",
    )
    parser.add_argument(
        "--quantiles",
        nargs="+",
        type=float,
        default=None,
        help="One or more upper quantiles for climate shift (e.g. --quantiles 0.9 0.95 0.99).",
    )
    parser.add_argument(
        "--skip-histograms",
        action="store_true",
        help="Skip histogram evaluation and only compute climate-change signals.",
    )
    parser.add_argument(
        "--skip-climate-shift",
        action="store_true",
        help="Skip climate-change evaluation and only compute histograms.",
    )
    
    parser.add_argument(
        '--save_name',
        type=str,
        default='',
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    quantiles = _normalize_quantiles(args.quantiles if args.quantiles is not None else [args.quantile])
    quantile_cols = [_quantile_shift_col(q) for q in quantiles]

    methods = [args.run_id]
    if args.methods is not None:
        methods.extend(args.methods)
    if args.include_benchmarks:
        methods.extend(args.benchmark_methods)
    methods = list(dict.fromkeys(methods))

    os.makedirs(args.output_dir, exist_ok=True)

    all_gcm_list, all_rcm_list, _, _ = get_rcm_gcm_combinations(args.data_path)
    pairs = _select_pairs(
        all_gcm_list=all_gcm_list,
        all_rcm_list=all_rcm_list,
        pair_tokens=args.pairs,
        gcm_filter=args.gcm,
        rcm_filter=args.rcm,
        limit_pairs=args.limit_pairs,
    )

    print(f"Selected {len(pairs)} GCM/RCM pairs")
    for gcm, rcm in pairs[:10]:
        print(f"  - {gcm} / {rcm}")
    if len(pairs) > 10:
        print("  ...")

    run_token = _safe_name(args.run_id)
    method_token = "-".join(_safe_name(m) for m in methods)
    pair_token = f"pairs{len(pairs)}"
    stem = f"{pair_token}_{args.save_name}__run-{run_token}__methods-{method_token}"

    meta_path = os.path.join(args.output_dir, f"meta_{stem}.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pairs": [{"gcm": gcm, "rcm": rcm} for gcm, rcm in pairs],
                "variables": args.variables,
                "run_id": args.run_id,
                "methods": methods,
                "include_benchmarks": args.include_benchmarks,
                "benchmark_methods": args.benchmark_methods,
                "n_locs": args.n_locs,
                "bins": args.bins,
                "seed": args.seed,
                "quantiles": quantiles,
                "hist_pooling": "sum_counts_over_pairs_with_fixed_edges",
                "climate_pooling": "average_pairwise_shifts",
            },
            f,
            indent=2,
        )
    print(f"Saved metadata: {meta_path}")

    # Histogram accumulators
    selected_rows = None
    selected_cols = None
    bin_edges_by_var: Dict[str, np.ndarray] = {}
    hist_acc = None  # method -> var -> dict(counts + n)

    # Climate scalar accumulators (pairwise-average shifts)
    climate_sums: Dict[Tuple[str, str], Dict[str, float]] = {}

    # Climate spatial accumulators (pairwise-average shifts at each location)
    spatial_sums: Dict[Tuple[str, str, str], np.ndarray] = {}
    spatial_shape: Dict[str, Tuple[int, int]] = {}

    for pair_idx, (gcm, rcm) in enumerate(pairs, start=1):
        print(f"[{pair_idx}/{len(pairs)}] Loading {gcm}/{rcm}...")

        true_inter, gen_inter = _load_pair_data_for_mode(
            gcm=gcm,
            rcm=rcm,
            variables=args.variables,
            mode="test_interpolation",
            run_id=args.run_id,
            methods=methods,
        )

        # Initialize histogram setup from first pair
        if not args.skip_histograms and hist_acc is None:
            first_var = args.variables[0]
            h, w = true_inter[first_var].shape[-2], true_inter[first_var].shape[-1]
            selected_rows, selected_cols = _select_locations(h, w, args.n_locs, args.seed)
            bin_edges_by_var = _estimate_fixed_bin_edges_from_first_pair(
                true_data=true_inter,
                gen_data=gen_inter,
                variables=args.variables,
                methods=methods,
                bins=args.bins,
                buffer_ratio=[0.25, 10, 0.5, 0.5],
            )

            hist_acc = {
                method: {
                    var: {
                        "true_counts": np.zeros(args.bins, dtype=np.float64),
                        "gen_counts": np.zeros(args.bins, dtype=np.float64),
                        "true_n": 0,
                        "gen_n": 0,
                    }
                    for var in args.variables
                }
                for method in methods
            }

        # Per-pair histogram update
        if not args.skip_histograms:
            for var in args.variables:
                edges = bin_edges_by_var[var]
                true_vals = _slice_values_at_locations(true_inter[var], selected_rows, selected_cols)
                true_counts, _ = np.histogram(true_vals, bins=edges, density=False)

                for method in methods:
                    gen_vals = _slice_values_at_locations(gen_inter[method][var], selected_rows, selected_cols)
                    gen_counts, _ = np.histogram(gen_vals, bins=edges, density=False)

                    hist_acc[method][var]["true_counts"] += true_counts
                    hist_acc[method][var]["gen_counts"] += gen_counts
                    hist_acc[method][var]["true_n"] += true_vals.size
                    hist_acc[method][var]["gen_n"] += gen_vals.size

        # Per-pair climate update
        if not args.skip_climate_shift:
            true_extra, gen_extra = _load_pair_data_for_mode(
                gcm=gcm,
                rcm=rcm,
                variables=args.variables,
                mode="test_extrapolation",
                run_id=args.run_id,
                methods=methods,
            )

            for var in args.variables:
                # scalar true
                t_inter = true_inter[var].reshape(-1)
                t_extra = true_extra[var].reshape(-1)
                key_true = ("true", var)
                climate_sums.setdefault(key_true, {"mean_shift": 0.0, **{qc: 0.0 for qc in quantile_cols}})
                climate_sums[key_true]["mean_shift"] += float(np.mean(t_extra) - np.mean(t_inter))
                for q, qc in zip(quantiles, quantile_cols):
                    climate_sums[key_true][qc] += float(np.quantile(t_extra, q) - np.quantile(t_inter, q))

                # scalar generated
                for method in methods:
                    g_inter = _flatten_generated(gen_inter[method][var])
                    g_extra = _flatten_generated(gen_extra[method][var])
                    key_m = (method, var)
                    climate_sums.setdefault(key_m, {"mean_shift": 0.0, **{qc: 0.0 for qc in quantile_cols}})
                    climate_sums[key_m]["mean_shift"] += float(np.mean(g_extra) - np.mean(g_inter))
                    for q, qc in zip(quantiles, quantile_cols):
                        climate_sums[key_m][qc] += float(np.quantile(g_extra, q) - np.quantile(g_inter, q))

                # spatial true
                true_mean_inter = _location_mean(true_inter[var])
                true_mean_extra = _location_mean(true_extra[var])
                true_mean_shift = true_mean_extra - true_mean_inter
                spatial_shape[var] = true_mean_shift.shape

                key = ("true", var, "mean_shift")
                if key not in spatial_sums:
                    spatial_sums[key] = np.zeros_like(true_mean_shift, dtype=np.float64)
                spatial_sums[key] += true_mean_shift

                for q, qc in zip(quantiles, quantile_cols):
                    tq_inter = _location_quantile(true_inter[var], q)
                    tq_extra = _location_quantile(true_extra[var], q)
                    tq_shift = tq_extra - tq_inter
                    key = ("true", var, qc)
                    if key not in spatial_sums:
                        spatial_sums[key] = np.zeros_like(tq_shift, dtype=np.float64)
                    spatial_sums[key] += tq_shift

                # spatial generated
                for method in methods:
                    gen_mean_inter = _location_mean(gen_inter[method][var])
                    gen_mean_extra = _location_mean(gen_extra[method][var])
                    gen_mean_shift = gen_mean_extra - gen_mean_inter

                    key = (method, var, "mean_shift")
                    if key not in spatial_sums:
                        spatial_sums[key] = np.zeros_like(gen_mean_shift, dtype=np.float64)
                    spatial_sums[key] += gen_mean_shift

                    for q, qc in zip(quantiles, quantile_cols):
                        gq_inter = _location_quantile(gen_inter[method][var], q)
                        gq_extra = _location_quantile(gen_extra[method][var], q)
                        gq_shift = gq_extra - gq_inter

                        key = (method, var, qc)
                        if key not in spatial_sums:
                            spatial_sums[key] = np.zeros_like(gq_shift, dtype=np.float64)
                        spatial_sums[key] += gq_shift

    n_pairs = len(pairs)

    # Finalize and save histograms
    if not args.skip_histograms:
        for method in methods:
            rows = []
            hist_npz = {
                "selected_rows": selected_rows,
                "selected_cols": selected_cols,
            }

            for var in args.variables:
                edges = bin_edges_by_var[var]
                widths = np.diff(edges)

                true_counts = hist_acc[method][var]["true_counts"]
                gen_counts = hist_acc[method][var]["gen_counts"]
                true_n = hist_acc[method][var]["true_n"]
                gen_n = hist_acc[method][var]["gen_n"]

                true_density = np.zeros_like(true_counts, dtype=np.float64)
                gen_density = np.zeros_like(gen_counts, dtype=np.float64)
                if true_n > 0:
                    true_density = true_counts / (true_n * widths)
                if gen_n > 0:
                    gen_density = gen_counts / (gen_n * widths)

                rows.append(
                    pd.DataFrame(
                        {
                            "variable": var,
                            "bin_left": edges[:-1],
                            "bin_right": edges[1:],
                            "true_density": true_density,
                            "generated_density": gen_density,
                        }
                    )
                )

                hist_npz[f"{var}__bin_edges"] = edges
                hist_npz[f"{var}__true_density"] = true_density
                hist_npz[f"{var}__generated_density"] = gen_density

            hist_df = pd.concat(rows, ignore_index=True)
            hist_df.insert(0, "method", method)
            hist_df.insert(0, "n_pairs", n_pairs)

            hist_csv = os.path.join(args.output_dir, f"hist_pooled_{stem}__{_safe_name(method)}.csv")
            hist_npz_path = os.path.join(args.output_dir, f"hist_pooled_{stem}__{_safe_name(method)}.npz")
            hist_df.to_csv(hist_csv, index=False)
            np.savez_compressed(hist_npz_path, **hist_npz)
            print(f"Saved pooled histogram CSV: {hist_csv}")
            print(f"Saved pooled histogram NPZ: {hist_npz_path}")

    # Finalize and save climate shift outputs (pairwise-average shifts)
    if not args.skip_climate_shift:
        climate_rows = []
        ordered_methods = [args.run_id, "true"] + [m for m in methods if m != args.run_id]
        for var in args.variables:
            for method in ordered_methods:
                key = (method, var)
                row = {
                    "method": method,
                    "variable": var,
                    "mean_shift": climate_sums[key]["mean_shift"] / n_pairs,
                }
                for qc in quantile_cols:
                    row[qc] = climate_sums[key][qc] / n_pairs
                climate_rows.append(row)

        climate_df = pd.DataFrame(climate_rows)
        climate_df.insert(0, "n_pairs", n_pairs)

        climate_csv = os.path.join(args.output_dir, f"climate_shift_pooled_{stem}.csv")
        climate_df.to_csv(climate_csv, index=False)
        print(f"Saved pooled climate-shift CSV: {climate_csv}")

        spatial_rows = []
        spatial_npz: Dict[str, np.ndarray] = {"quantiles": np.array(quantiles, dtype=float)}

        for var in args.variables:
            h, w = spatial_shape[var]
            row_idx, col_idx = np.indices((h, w))
            for method in ordered_methods:
                mean_avg = spatial_sums[(method, var, "mean_shift")] / n_pairs
                row = {
                    "method": method,
                    "variable": var,
                    "row": row_idx.reshape(-1),
                    "col": col_idx.reshape(-1),
                    "mean_shift": mean_avg.reshape(-1),
                }
                spatial_npz[f"{method}__{var}__mean_shift"] = mean_avg

                for qc in quantile_cols:
                    q_avg = spatial_sums[(method, var, qc)] / n_pairs
                    row[qc] = q_avg.reshape(-1)
                    spatial_npz[f"{method}__{var}__{qc}"] = q_avg

                spatial_rows.append(pd.DataFrame(row))

        spatial_df = pd.concat(spatial_rows, ignore_index=True)
        spatial_df.insert(0, "n_pairs", n_pairs)

        spatial_csv = os.path.join(args.output_dir, f"climate_shift_spatial_{stem}.csv")
        spatial_npz_path = os.path.join(args.output_dir, f"climate_shift_spatial_{stem}.npz")
        spatial_df.to_csv(spatial_csv, index=False)
        np.savez_compressed(spatial_npz_path, **spatial_npz)
        print(f"Saved spatial climate-shift CSV: {spatial_csv}")
        print(f"Saved spatial climate-shift NPZ: {spatial_npz_path}")

    print("Done.")

if __name__ == "__main__":
    main()
