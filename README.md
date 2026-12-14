# Synthetic-to-real transfer of model and explanation rankings in predictive maintenance

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25206507.svg)](https://doi.org/10.5281/zenodo.25206507)

Code, analysis plan, per-run output and result tables. Author: Jobin Varghese (Villa College).

Many studies compare and explain failure classifiers on AI4I 2020, a synthetic benchmark. This study asks whether the model rankings found there hold on real data: MetroPT-3 (air compressor of a metro train) and a hydraulic test rig. Six models are ranked by accuracy (AUPRC), by how faithful their SHAP explanations are, and by how stable those explanations are across training seeds.

## Main results
Agreement between the synthetic and the real ranking is Kendall's tau-b with a 98.33% bootstrap interval (`results/table_transfer_supplement.csv`).

| Ranking | Agreement | Planned decision | Limits (exploratory checks) |
|---|---|---|---|
| Accuracy | 0.69 [0.00, 1.00] | **not confirmed** | on the decision boundary |
| SHAP faithfulness | 0.87 [0.20, 1.00] | criterion met | not met with the normalised metric |
| SHAP stability | 0.60 [0.28, 0.97] | criterion met | not met without logistic regression |

## Contents
| Path | What it is |
|---|---|
| `PREREGISTRATION.md` | Analysis plan, fixed on 11 December 2026 before any full run. It was **not** filed in a public registry, so it is best called a pre-specified plan. The author line was shortened (an acknowledgement and internal project notes were removed); nothing else was changed. |
| `DEVIATIONS.md` | Changes to the plan, corrections and the exploratory checks. The "Step 2 review" named there was an internal, AI-assisted check before submission, not journal peer review. |
| `code/pm08.py` | Main experiment: preparation, tuning, training, SHAP, faithfulness, seed study, statistics |
| `code/pm08_supplement.py`, `code/pm08_h4_tiesafe.py` | Planned 10,000-resample analysis; tie-safe version of H4. `table_transfer_supplement.csv` is the table of record for H1-H3; `SUMMARY.md` and `table_transfer.csv` come from the first analysis with 2,000 resamples (deviation D2). |
| `code/pm08_referee_checks.py`, `code/pm08_h1_convergence.py` | Exploratory checks (D4) |
| `code/pm08_bootstrap_distribution.py` | Bootstrap distribution behind the three planned tests |
| `code/make_figures_v2.py`, `code/make_figures_v3.py` | Figures, including the three-dimensional ones |
| `code/equations.py` | The equations in LaTeX and their conversion to Word maths |
| `code/download_data.py`, `code/unpack_results.py`, `code/verify_results.py` | Data download with checksums, unpacking, check of the stored tables |
| `results/` | Result tables |
| `results_pm08.zip` | Everything the main run wrote: metrics (`runs/`), tuning trials (`tuning/`), SHAP values (`phi/`), per-row faithfulness (`faith_rows/`) |
| `kaggle/` | Notebook used for the run (CPU only, about four hours) |

Two notes on reading the plan and the deviations log. (1) They name two sources wrongly: `ndao2025xai` studies C-MAPSS, not AI4I, and the source article of MetroPT-3 is Davari et al. (2021), not `veloso2022metropt`. (2) They mention working files that are not part of this release (`RESULTS_SUMMARY.md`, the first draft, `logs/`).

## Data
No dataset is stored here. All three come from the UCI Machine Learning Repository under CC BY 4.0: [AI4I 2020](https://doi.org/10.24432/C5HS5C), [MetroPT-3](https://doi.org/10.24432/C5VW3R) and [condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21). `data/SOURCES.md` has the links and the SHA-256 of every file.

## Check the results (no training, no data download)
```
pip install -r requirements.txt
python code/unpack_results.py work
python code/verify_results.py work
python code/make_figures_v2.py work/results figures
python code/make_figures_v3.py work figures design boot criteria3d regret gtimp
```

The other figures (`data3d`, `seedimp`, `shap3d`, `corr`) also need the prepared data:
```
python code/download_data.py work
PM08_ROOT=work python code/pm08.py --prepare
python code/make_figures_v3.py work figures
```
In PowerShell, set the variable first: `$env:PM08_ROOT = "work"`. The prepared data match the original run; with a newer pandas, MetroPT-3 values can differ by rounding (at most 2e-6 in our check with pandas 3.1.2).

## Rerun the experiment
See `kaggle/HOW_TO_RUN.md`.

## Versions
- **1.0.0**: first release.

## Licence
MIT for the code. The datasets and values derived from them keep CC BY 4.0; please cite their authors.
