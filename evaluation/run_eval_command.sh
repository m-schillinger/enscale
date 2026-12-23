
####################

# enscale review version
nice -n 7 python run_evals_script_parallel_revised.py --save_name "full_no-onehot-gcm" --subfolder "maybritt"  --run_id "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm" "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm_temporal" -1 -2 -3 -7 -8 -11 -12 -13 -15 -17 --project_specifier maybritt --variables tas pr sfcWind rsds --num_samples 9 --not_load_gan --not_load_benchmarks --not_load_diffusion
nice -n 7 python run_evals_script_parallel_revised.py --save_name "full_with-acf2" --subfolder "benchmarks" --run_id "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm" -1 -2 -3 -7 -8 -11 -12 -13 -15 -17 --project_specifier maybritt --variables tas pr sfcWind rsds --num_samples 9 --period 2030-2039

# enscale review per gridpoint
nice -n 7 python run_evals_script_metrics_per_gridpoint.py --save_name "full_no-onehot-gcm" --subfolder "maybritt" --run_id "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm" "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm_temporal" --run_quantiles --mode test_interpolation

# enscale review version, extrapolation
nice -n 7 python run_evals_script_parallel_revised.py --save_name "full_no-onehot-gcm" --subfolder "maybritt"  --run_id "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm" "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm_temporal" -1 -2 -3 -7 -8 -11 -12 -13 -15 -17 --project_specifier maybritt --variables tas pr sfcWind rsds --num_samples 9 --not_load_gan --not_load_benchmarks --not_load_diffusion --period 2090-2099
nice -n 7 python run_evals_script_parallel_revised.py --save_name "full_with-acf2" --subfolder "benchmarks" --run_id "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm" -1 -2 -3 -7 -8 -11 -12 -13 -15 -17 --project_specifier maybritt --variables tas pr sfcWind rsds --num_samples 9 --period 2090-2099

# enscale review version, gcm extrapolation
nice -n 7 python run_evals_script_parallel.py --save_name "no-onehot-gcm_extrap" --subfolder "maybritt" --run_id "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm" -1 -2 -3 -7 --project_specifier maybritt --variables tas pr sfcWind rsds --num_samples 9 --not_load_gan --not_load_benchmarks --not_load_diffusion --gcm_extrapolation

# per gridpoint for review
nice -n 7 python run_evals_script_metrics_per_gridpoint.py --save_name "run0_no-onehot-gcm_review" --subfolder "maybritt" --run_id "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm" "maybritt_zeros-constant_dec-1e-3_onehot-no-gcm_temporal" --run_quantiles --run_temporal --run_univariate --mode test_interpolation --run_index 0
