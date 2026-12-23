Sections in this readme:
- Using the pre-trained EnScale model
- Dataloading options
- Training your own EnScale model

# Using the pre-trained EnScale model

**Note:** You can run both EnScale and EnScale-t. They have separate checkpoints. Inference for EnScale-t relies on EnScale as well (for the sampling at the first time step). 

## Data preprocessing
- Check the dataloading options below and convert your predictor files accordingly.
- Convert variables to the following units:
    - temperature: Celsius
    - precipitation:  mm/day
    - rsds: W/m^2
    - sfcWind: m/s
    - psl: Pa
- grid: regular 2.5 degree lonlat grid (see [Huggingface](https://huggingface.co/maybrittsch/enscale))
- select region: Process with cdo -sellonlatbox,320,50,25,75 or select the equivalent region otherwise.

Note: The pre-trained EnScale currently needs all five variables.

Put your predictors in a folder; for more details on dataloading, see below.

## Checkpoints and helpers

- Find checkpoints on [Huggingface](https://huggingface.co/maybrittsch/enscale). There are five checkpoints for the five stages of the EnScale framework.
- In addition also on [Huggingface](https://huggingface.co/maybrittsch/enscale): Statistics for standardization. Download these into one folder and set `data.preprocessing.stats.root` to that folder in the `config_train_*.yaml` files. Inference reads the stats from two places:
    - inputs are normalised with the stats of the inference config, which it inherits from `config_train_coarse.yaml` (via `inherits_from`);
    - outputs are transformed back with the stats of the last stage's config (`config_train_super_step4.yaml`), and only when that stage outputs the full high resolution.

  The filenames inside the folder follow `data.preprocessing.stats.pattern`; keep the defaults if you use the downloaded files as they are.

## Relevant files

- `eval_hierarchical.py`: File to actually create the predictions.
- In the folder `configs_enscale_published`:
    - `config_inference_hierarchical.yaml`: actual config for inference
    - `config_train*`: train configs; these can be left untouched if only inference is done

Adjust `config_inference_hierarchical.yaml` for your needs.
- choose `test` or `inference` mode
    - For `inference.split: test`, ground-truth HR targets are expected in the dataloader setup (for evaluation workflows).
    - For `inference.split: inference`, the loader can run without HR targets; target placeholders are used internally and only model predictions are written.
- put the folder name / path to predictors in `inference.data_modes.<split>.default.folder` (see "Folder setup by workflow" below)
- optional: you can have several submodes for testing / inference (e.g. different periods / different model groups etc.)

## Running the scripts

All scripts are run from the `enscale/` folder and take a single config file.

**Inference with the pre-trained models**
```bash
python eval_hierarchical.py --config configs_enscale_published/config_inference_hierarchical.yaml    # EnScale
python eval_hierarchical.py --config configs_enscale-t_published/config_inference_hierarchical.yaml  # EnScale-t
```
Optional overrides: `--split test|inference`, `--submode NAME` (or `--submodes A B` for several in one run), `--device cuda|cpu`.

## Checkpoints

Each entry in `inference.stages` selects its own checkpoint via `checkpoint_source`. There are three ways to do this.

**1) Pretrained checkpoint (exact file)** — e.g. the checkpoints downloaded from Huggingface:

```yaml
checkpoint_source: pretrained
checkpoint_path: "/some/folder/my_model.pt"   # exact file, used verbatim
```

`epoch`, `checkpoint_file` and `train_run_dir` play no role here. `checkpoint_path` is only allowed with `pretrained`; the config validation rejects it under `train_output`.

**2) Output of your own training run, directory reconstructed automatically:**

```yaml
checkpoint_source: train_output
epoch: 199                        # -> <save dir>/model_199.pt
# or: checkpoint_file: "model_best.pt"   # used as-is
```

The directory is rebuilt from the stage's train config (`config_path`) with the same logic that training uses to choose its save directory (`build_save_dir`, e.g. `results/coarse/var-.../hd-12_...`). The filename is then appended: `model_<epoch>.pt` if `epoch` is set, or `checkpoint_file` as-is. One of `epoch` or `checkpoint_file` is required.

**3) Output of your own training run, explicit directory:**

```yaml
checkpoint_source: train_output
train_run_dir: "/some/folder/my_coarse_run/"
epoch: 199                        # -> /some/folder/my_coarse_run/model_199.pt
```

Use this if the run was moved or saved under a different name. `checkpoint_file` works here as well instead of `epoch`.

In all cases, inference fails early with a `FileNotFoundError` if the resolved checkpoint does not exist. The resolved paths per stage are stored in the output `manifest.pt`.

## Interpreting the output

When running hierarchical inference (via `eval_hierarchical.py`), predictions are saved as PyTorch tensors.

Output location:
- all outputs go below `general.save_dir_root` (default in the provided configs: `results`, relative to the working directory). The inference config inherits it from the train config via `inherits_from`, or you can set it directly in the inference config.
- the predictions are written to:
    - `{save_dir_root}/{inference.output_subdir}/{inference.split}/{submode}/`
    - where `{submode}` is the selected submode, or `default` if none is set.

The same `save_dir_root` is the root for training runs (checkpoints and logs), and it is used to rebuild checkpoint paths for `checkpoint_source: train_output`.

Legacy: older configs use `general.server` (`ada` or `euler`) to choose between `general.save_dir_root_local` and `general.save_dir_root_server`. This is still supported when `save_dir_root` is not set.

Saved files:
- `manifest.pt`: metadata dictionary with run info, selected split/submode, sample size, and resolved checkpoint paths per stage.
- `run_idx{K}.pt`: predictions for run index `K` (one file per selected run).

Prediction tensor format (`run_idx{K}.pt`):
- shape: `[N, V, P, S]`
    - `N`: number of timesteps/samples in the selected dataset split
    - `V`: number of target variables (`len(data.variables)`)
    - `P`: number of HR pixels per variable (flattened spatial dimension)
    - `S`: number of stochastic samples (`inference.sample_size`)
- values are saved after unnormalization, in physical units.


## Potential caveats
The current ECDF transform only generates data within the support of the used training data. There will be no extreme values generated larger than the most extreme value in the eight RCM simulations used during training.

# Dataloading options

We've implemented several options for dataloading.
- `cordex_ensemble`: load one run (or several runs) using CORDEX naming patterns with `{gcm}` and `{rcm}` placeholders.
- `single_pair`: load directly from one LR/HR file pair (or one file per variable).
- `pattern`: load by generic glob/path templates, optionally concatenating multiple matched files.

All options use the same core `data` config fields:
- `variables`: HR target variables to predict.
- `variables_lr`: LR input variables. If omitted, `variables` are used.
- `kernel_size_lr`, `kernel_size_hr`: optional coarsening setup.
- `train` and `validation`: mode-specific folder/pattern/file overrides for training/validation.
- `preprocessing`: unit correction + normalization settings.

For inference/test, split-specific dataloading is configured in `inference.data_modes` (`test` and `inference` groups with `default` and optional `submodes`).

## Folder setup by workflow

### A) Run only inference (use a pre-trained model)

Typical setup:
- one folder for the split you evaluate as `test` (optional)
- one folder for custom deployment data as `inference`
- optional subfolders if you want multiple scenarios/regions via `submodes`

Note: in the test mode, it is required to also have ground truth high-res data.
Inference mode is designed for cases where only predictors are available; targets are set to zero.

Example layout:
- `my_data/test/default/`
- `my_data/test/interpolation_2030s/`
- `my_data/test/extrapolation_2090s/`
- `my_data/inference/default/`
- `my_data/inference/new_region_a/`

How to map this in config:
- set `inference.split` to `test` or `inference`
- set `inference.submode` if needed
- define `inference.data_modes.test.default.folder` and optional `inference.data_modes.test.submodes.*.folder`
- define `inference.data_modes.inference.default.folder` and optional `inference.data_modes.inference.submodes.*.folder`

The final filepath is built from your selected reader and pattern settings, for example:
- CORDEX reader: `data.cordex.root` + folder + `data.cordex.*_pattern`
- pattern reader: `data.data_dir` + folder + `data.pattern.*_pattern`

### B) Train your own model

Typical setup:
- `train` folder required
- `valid` folder optional (only used if `training.validation_size: 0`; otherwise validation is sampled from train, see "Validation data" below)
- `test` and `inference` folders optional for later evaluation/deployment

Example layout:
- `my_data/train/`
- `my_data/valid/` (optional)
- `my_data/test/default/` (optional)
- `my_data/inference/default/` (optional)

How to map this in config:
- training uses `data.train` and `data.validation`
- inference/evaluation later uses `inference.data_modes`
- if LR and HR are stored separately, use `folder_lr` and `folder_hr`

## 1) `cordex_ensemble`

Use this when your files follow CORDEX run naming and you want model-run selection/ensemble encoding.

Required fields:
- `data.type: cordex_ensemble`
- `data.cordex.root`
- `data.cordex.lr_pattern`
- `data.cordex.hr_pattern`
- `data.runs` (`selection: first_n|explicit`, see "Selecting runs" below)

### Selecting runs

Preferred way, pick runs by index:

```yaml
data:
  runs:
    selection: explicit
    indices: [0, 1]
```

or take the first `n_models` runs:

```yaml
data:
  runs:
    selection: first_n
    n_models: 2      # -> runs 0, 1
```

Legacy: `data.run_indices: [0, 1]` still exists for older configs. If it is set, it takes precedence over `data.runs`.

Supported placeholders in pattern strings:
- `{root}`, `{folder}`, `{var}`, `{gcm}`, `{rcm}`, `{variant}`, `{file_suffix}`, `{split}`, `{submode}`, `{var_suffix}`

Mode overrides (`data.train` / `data.validation`) can set:
- `folder`
- `folder_lr`, `folder_hr`
- `file_suffix`
- `lr_pattern`, `hr_pattern`

Template: `config_examples/dataloading/cordex_ensemble.yaml`

## 2) `single_pair`

Use this when data is already assembled in fixed files.

Required fields:
- `data.type: single_pair`
- either `data.single_pair.lr_file` + `data.single_pair.hr_file`
- or `data.single_pair.lr_files` + `data.single_pair.hr_files` mappings by variable name

Notes:
- If `lr_file`/`hr_file` are set, they are used as defaults for all variables.
- Per-variable entries in `lr_files`/`hr_files` override the defaults.
- `data.train`/`data.validation` can also override with mode-local `lr_files`/`hr_files`.

Template: `config_examples/dataloading/single_pair.yaml`

## 3) `pattern`

Use this when your files do not follow CORDEX naming but can be addressed via string patterns or glob expressions.

Required fields:
- `data.type: pattern`
- `data.data_dir`
- `data.pattern.lr_pattern`
- `data.pattern.hr_pattern`

Pattern behavior:
- Supports placeholders: `{root}`, `{folder}`, `{var}`, `{file_suffix}`, `{split}`, `{submode}`, `{var_suffix}`.
- If pattern contains glob tokens (`*`, `?`, `[]`), all matches are loaded.
- If multiple files are matched, they are concatenated along `data.pattern.concat_dim`.
- Set `data.pattern.allow_multi_file: false` to enforce single-match behavior.

Template: `config_examples/dataloading/pattern.yaml`

## Variable-specific filename suffixes

All reader types support suffix injection before file extension:
- `data.lr_var_suffix_default`, `data.hr_var_suffix_default`
- `data.lr_var_suffix_by_var`, `data.hr_var_suffix_by_var`

If `{var_suffix}` is present in a pattern, it is substituted directly. Otherwise, the suffix is inserted before the extension automatically.

# Training your own EnScale model

**Note:** You can train both EnScale and EnScale-t. They need to be trained separately with their own config files. Inference for EnScale-t relies on a trained EnScale model as well (for the sampling at the first time step). 


## Running the scripts

All scripts are run from the `enscale/` folder and take a single config file.

**Inference with the pre-trained models**
See above.

**Training** (one call per stage; for EnScale-t use the configs in `configs_enscale-t_published/`)
```bash
# coarse stage (also the temporal coarse stage, via model.temporal: true)
python train_only-coarse.py --config configs_enscale_published/config_train_coarse.yaml
# super-resolution steps 1–4
python train_only-super_multivariate.py --config configs_enscale_published/config_train_super_step1.yaml
# temporal super-resolution steps (EnScale-t)
python train_only-super_multivariate_temporal-v2.py --config configs_enscale-t_published/config_train_super_step1.yaml
```

**Normalisation statistics**: see `python compute_norm_stats_general.py --help` and `python compute_uniform_prenorm_data.py --help`.


## Example configs

Templates live in `config_examples/` (paths inside them are relative to each file):
- `train/coarse.yaml`, `train/super.yaml`: full training configs for the coarse stage and one super-resolution step (16 -> 8).
- `train/coarse_temporal.yaml`, `train/super_temporal.yaml`: temporal variants; they inherit from the marginal configs via `inherits_from` and only set `model.temporal: true`.
- `inference/hierarchical.yaml`: hierarchical inference (coarse + first super step); `inference/hierarchical_temporal.yaml` adds the temporal (autoregressive) chain.
- `dataloading/{cordex_ensemble,pattern,single_pair}.yaml`: partial templates for the three dataloading options (only `data` is set).

Partial templates state at the top which sections are missing and where to find them. The full 5-stage setups used in the paper are in `configs_enscale_published/` and `configs_enscale-t_published/`.

## Data folders

Recommended split layout:
- required: train
- optional: valid
- optional: test
- optional: inference

For training:
- `data.train.folder` (or `data.train.folder_lr` / `data.train.folder_hr`) should point to training files
- `data.validation.folder` (or `folder_lr` / `folder_hr`) should point to validation files if you keep a separate validation dataset

For inference/evaluation:
- use `inference.data_modes.test.*` for benchmark-style test datasets where also ground-truth HR data is available
- use `inference.data_modes.inference.*` for deployment/custom datasets, for cases where only predictors are available

### Validation data

`data.train` and `data.validation` describe data locations. Validation data comes from exactly one of two sources:
- **Random subset of the training data**: used when `training.validation_size > 0` (fraction of training samples, split with `data.random_state`).
- **Dedicated validation folder** (`data.validation.*`): used **only** when `training.validation_size: 0`.

Note: the default is `training.validation_size: 0.1`. If you keep a separate validation folder, you must set `validation_size: 0` explicitly, otherwise the folder is ignored.

## Data normalisation

We implemented multiple options to pre-process the data before training the model.
See helpers `normalise` and `unnormalise` in `utils.py`.
Note: These require computation of normalisation statistics separately (which are then loaded from disk). 
In some cases, also normalising the data is slow, so we normalise the data once, save it on disk and then load the normalised data directly.

Normalisation options (all of them are done separately for each climate variable):
- primitive: simple scaling of entire field by fixed constants
- normalise_pw: scaling pointwise, i.e., subtract mean and divide by std for each location separately (where mean and std for each location are pre-computed and saved on disk)
- normalise_scalar: scaling of the entire field by mean and std
- uniform: transformation to uniform pointwise; load pre-computed ECDF from disk and interpolate data to it

**Notes on uniform distribution:**
- normalisation is costly, so we did this in advance and then only load the normalised data from disk. `normalise` for `norm_method = "uniform"` is not called during training
- the config files support loading normalized data from data, this skips applying the normalization in dataloading
- we provide a script to pre-normalize data to uniform and save it on disk (see below)
- ECDF computation can be done only on a subset of the data, this makes computations faster, but potentially decreases the accuracy of the transformation
- uniform transformation can be combined with logit transformation or "normal" transformation: logit just applies the logit function to map from normalised data (which are probabilities between 0 and 1) to the real line; "normal" transformation applies the inverse of the standard normal CDF to map to the real line, so the resulting data are "normal scores". This is applied *after* loading the data from disk.

### Computing normalization statistics:

The normalization statistics are generated with two dedicated scripts:
- `compute_norm_stats_general.py`: computes stats from train data folders by variable, with automatic discovery or per-variable subset filtering.
- `compute_uniform_prenorm_data.py`: turns HR data into pre-normalized uniform fields using saved ECDF stats. Note: For flexibility, it does not include the logit/normal transform.

Both scripts keep the existing payload formats used by training:
- `normalise_scalar`: mean/std over the whole field
- `normalise_pw`: mean/std per pixel
- `uniform`: ECDF matrix for HR data only

Supported options in `compute_norm_stats_general.py`:
- HR and LR data
- `normalise_scalar`, `normalise_pw`, and `uniform`
- with and without sqrt
- HR uniform subsampling via `--subsample-size` (i.e. compute the ECDF on a random subset of timesteps only)

Supported options in `compute_uniform_prenorm_data.py`:
- HR data only
- 1/(n+1) inverse ECDF transform
- flipped ECDF matrix back to xarray orientation
- precip zero handling via `--zero-mode constant|random_ties|random_image`

### EnScale training

In the paper, the EnScale framework consists of several steps. *Currently, you need a separate config file for each step.* 

- The config files for the several super-resolution steps can be identical up to the kernel size parameters (kernel_size_lr, kernel_size_hr).
- But for full flexibility, we still keep the config files separately, in case one wants to adjust hyperparameters for each stage. E.g. often a smaller batch size is needed for later stages due to larger memory constraints, and later models converge after fewer epochs already.

### Notes on config parameters

A train config has the sections `general`, `data`, `model`, `loss`, `local_layers` and `training`. Not every parameter is used in every stage: which model is built depends on the stage (training script) and a few switches in `model`.

**Coarse stage** (`train_only-coarse.py`): the model type is chosen by `model.method`:
- `eng` (used in EnScale): stochastic MLP (`StoUNet`) trained with the energy loss. Uses `model.num_layer`, `hidden_dim`, `noise_dim`, `noise_std`, `bn`, `mlp` (residual blocks), `out_act`, `dropout`, `preproc_layer`/`preproc_dim`, `layer_shrinkage`. `model.split_coarse_model: true` trains one such model per run (8 models).
- `nn_det`: deterministic MLP (same parameters, no noise).
- `residual`, `residual_from_mean`: deterministic mean model plus stochastic residual model.
- `linear`: linear baseline.

`model.temporal: true` (only with `method: eng`) adds the previous timestep as input (EnScale-t). The `local_layers` section is not used in the coarse stage.

**Super-resolution stages** (`train_only-super_multivariate.py`): the model type is chosen by the switches below, checked in this order:
1. `model.conv: true` → convolutional generator (`Generator16x` / `Generator4x` / `Generator2x`, depending on `kernel_size_lr / kernel_size_hr`). Uses `model.conv_dim`.
2. `model.conv_concat: true` → convolutional generator with noise concatenated as channels (4x only). Uses `model.conv_dim`, `num_noise_channels`.
3. `model.use_local_layers: true` (used in EnScale) → local upsampling + residual model (`RectUpsampleWithResiduals`). Its architecture is taken from `local_layers` (`num_neighbors_ups`, `num_neighbors_res`, `latent_dim`, `mlp_depth`, `noise_dim_mlp`, `double_linear`, `not_split_residuals`, plus the extra losses `add_intermediate_loss`, `add_mse_loss`/`lambda_mse_loss`). From the `model` block, only `hidden_dim` (hidden width of the local MLPs), `one_hot_in_super` and `one_hot_only_in_ups` are used; `num_layer`, `noise_dim`, `bn`, etc. are ignored.
4. otherwise → dense stochastic MLP (`StoUNet`), with the same `model` parameters as the coarse `eng` model.

**Temporal super-resolution stages** (`train_only-super_multivariate_temporal-v2.py`): always the local-layers model (`use_local_layers: true` is required, `double_linear` is not supported). It uses the same `local_layers` parameters and `model.hidden_dim` as above.

The `data.kernel_size_lr` / `data.kernel_size_hr` pair defines the resolution step of a stage (e.g. 16 → 8) and is the main difference between the configs of the super-resolution steps.