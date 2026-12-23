# EnScale

This repository contains implementations for the paper [EnScale: Temporally-consistent multivariate generative downscaling via proper scoring rules](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025MS005593) by M. Schillinger, M. Samarin, X. Shen, R. Knutti, N. Meinshausen. 

**Note:** The EnScale implementation in this repo is a partly-human, partly-LLM generated version of the EnScale code, hopefully more flexible and easier to handle than the code which was released earlier on [zenodo](https://doi.org/10.5281/zenodo.21223734) together with the paper publication. I've tried my best to test and document the different options. But probably there are still mistakes. In case of questions, please contact me (Maybritt: maybritt.schillinger@tum.de) or create a GitHub issue.

## Folder enscale

Implementation of EnScale.

### Used pre-trained EnScale model

**Workflow**

- download checkpoints from [Huggingface](https://huggingface.co/maybrittsch/enscale)
- download normalization statistics from [Huggingface](https://huggingface.co/maybrittsch/enscale)
- create a config file for inference (examples are in the `enscale` folder)
- generate samples from EnScale with `eval_hierarchical.py`

For more details, see `readme_enscale.md` in the folder `enscale`.

### Re-train your own EnScale model

**Workflow**
- preprocess data to match the supported formats
- (optional) compute statistics for standardization of the data
- create config files, a separate config file for each step of the EnScale hierarchy (examples are in the `enscale` folder) 
- train several steps of EnScale separately (`train_only-super_multivariate.py` and `train_only-coarse.py`, optionally `train_only-super_multivariate_temporal-v2.py`)
- create a separate config file for inference
- generate samples from EnScale with `eval_hierarchical.py`
  
For more details, see `readme_enscale.md` in the folder `enscale`.

## Folder benchmarks

Simple baselines from the paper (analogues, EasyUQ). Code unchanged compared to the [Zenodo](https://doi.org/10.5281/zenodo.21240418) (at time of publication of the paper).

## Folder evaluation

Functions to calculate evaluation metrics.
A script to run them in an automated fashion is given in `run_evals_script_parallel_revised.py` and one call of this script to reproduce the results of the paper is in `run_eval_command.sh`.
Some metrics which are calculated in each grid point as well (Fig. 9), are not included in the above script and are calculated separately in `run_evals_script_metrics_per_gridpoint.py`. Histograms and climate change trend were added during the review process and are calculated in `eval_hist_cc_trend.py`.
Files included for completeness, they are copied from [Zenodo](https://doi.org/10.5281/zenodo.21240418).

## Folder plotting

Scripts / notebooks to generate plots and tables as in the paper. Uses outputs from the evaluation scripts.
Files included for completeness, they are copied from [Zenodo](https://doi.org/10.5281/zenodo.21240418).

## Folder conda

Two .yml files for conda environments:
- environment_reproduce_preprint.yml: exported automatically, for exact reproducibility of results in the paper
- environment_modern.yml: reduced package list with more recent python version, recommended for users

Both environments yield identical results (up to numerical noise).

## Folder enscale_review_version

Backup of copy code which was used to create the published version of EnScale, as in the [Zenodo record](https://doi.org/10.5281/zenodo.21223735). Less general than the code in `enscale`. Note: the folder `enscale` aims to be a more general interface with more flexibility.
