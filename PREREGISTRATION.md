# PM-08 pre-registration: do model rankings and SHAP explanations found on a synthetic PdM benchmark transfer to real data?
Fixed 11 Dec 2026, before any PM-08 model was trained on real or synthetic data. The only exception is local smoke tests on tiny subsets; their numbers are never used. Changes after this date go in `DEVIATIONS.md`, with the date and the reason.
Author: Jobin Varghese.

## 1. Claim (one primary question)
AI4I 2020 (matzka2020ai4i) is a **synthetic** PdM benchmark. Many papers use it to choose models and to "explain" failures with SHAP (lundberg2017shap; e.g. ndao2025xai). **Do the conclusions drawn on it predict what happens on real PdM data?** Real data here means MetroPT-3 (field data from train air compressors; veloso2022metropt) and the hydraulic test rig (real sensors on a lab rig; helwig2015hydraulic).

We ask this for three things a practitioner reads off a benchmark:
- **Q1, accuracy ranking:** which model classifies failures best (AUPRC).
- **Q2, explanation faithfulness:** how faithfully each model's SHAP attributions rank the features that drive its own predictions (deletion/insertion tests).
- **Q3, explanation stability:** how stable each model's SHAP attributions are across training seeds.

Primary evidence: agreement between the **model ranking on the synthetic tasks** and the **model ranking on the real tasks**, for Q1–Q3. It is set against agreement *between* the real datasets, which is the best one could expect from any proxy benchmark.

**Not the question:** PM-03 compares anomaly-detection *metrics* (point-adjust and similar) on MetroPT-3 and ranks unsupervised detectors. PM-08 uses supervised tabular classifiers on a different representation (10-minute windows, labelled pre-failure periods) and asks about synthetic-to-real *transfer*. No results table is shared with PM-03, and MetroPT-3 is read-only from the copy PM-03 downloaded.

### Hypotheses
- **H1 (ranking transfer, Q1).** Kendall τ_b between the pooled synthetic ranking and the pooled real ranking of the 6 models (§5) is > 0. Its 95 % bootstrap CI (Bonferroni-adjusted over Q1–Q3, i.e. 98.33 %) excludes 0.
- **H2 (faithfulness transfer, Q2).** The same test for the ranking by the faithfulness gain ΔF (§7).
- **H3 (stability transfer, Q3).** The same test for the ranking by seed stability S_seed (§7).
- For each Q, the transfer is also compared with a **real-to-real reference**. τ̄_SR is the mean τ_b over all (synthetic task, real task) pairs. τ̄_RR is the mean τ_b over the cross-dataset real pairs (MetroPT-3 against each hydraulic task). "Synthetic predicts real as well as another real dataset does" holds if the bootstrap CI of τ̄_SR − τ̄_RR includes 0 or lies above it. "It predicts worse" holds if the CI lies below 0.
- **H4 (level shift, secondary).** For each model, ΔF and S_seed are higher on synthetic tasks than on real tasks. Measured by Cliff's δ with a bootstrap CI, with a feature-count-matched check (§8 S1).
- **H5 (proxy validity, secondary).** On the AI4I failure-mode tasks, the generating rules are known (§2). There, the faithfulness gain ΔF correlates positively with ground-truth recovery GT@k (Spearman over runs). This asks whether the deletion/insertion metrics we must rely on for real data track the truth where truth is available.

### Decision rule per Q
- **"Transfers":** lower CI bound of τ_b(S, R) > 0.
- **"No evidence of transfer":** the CI includes 0.
- **"Reverses":** upper CI bound < 0.
- The real-to-real comparison is reported alongside, using the wording fixed above.

## 2. Datasets and tasks
| ID | Dataset | Nature | Source and licence | Tasks (binary; positive = failure / severe fault) |
|---|---|---|---|---|
| D12 | AI4I 2020 (matzka2020ai4i) | **synthetic**; 10,000 rows | UCI id 601, DOI 10.24432/C5HS5C, CC BY 4.0 | **S1** any machine failure (339 positives); **S2** HDF (115); **S3** PWF (95); **S4** OSF (98); **S5** TWF (46) |
| D14 | Hydraulic system condition monitoring (helwig2015hydraulic) | **real sensors**, lab test rig; 2,205 load cycles of 60 s | UCI id 447, DOI 10.24432/C5CW21, CC BY 4.0 | most severe class of each component: **R2** cooler = 3 % ("close to total failure"); **R3** valve = 73 % ("close to total failure"); **R4** internal pump leakage = 2 ("severe"); **R5** accumulator = 90 bar ("close to total failure") |
| D13 | MetroPT-3 (veloso2022metropt; davari2021metropt) | **real field data**, metro train air-production unit, Feb–Aug 2020 | UCI id 791, DOI 10.24432/C5VW3R, CC BY 4.0; local copy from PM-03, SHA-256 `aab991a9…721a` | **R1** pre-failure / failure: a 10-min window is positive if it overlaps [start − 2 h, end] of one of the 4 reported air-leak failures |

That gives 5 synthetic tasks and 5 real tasks from 2 real datasets. The AI4I failure-mode tasks are the synthetic counterpart of the 4 hydraulic component tasks.

**Ground truth (AI4I only; matzka2020ai4i, UCI page)** for H5:
- HDF: {air temperature, process temperature, rotational speed}
- PWF: {torque, rotational speed}
- OSF: {tool wear, torque, type}
- TWF: {tool wear}
- S1 (any failure) has no single ground truth and is not used for H5.

## 3. Features (fixed; tabular, as in the AI4I literature)
- **AI4I (M = 6):** type (L/M/H → 0/1/2), air temperature, process temperature, rotational speed, torque, tool wear. **Excluded:** UDI, Product ID, and the five failure-mode flags. Using those as inputs is a known leak in AI4I papers.
- **Hydraulic (M = 34):** per cycle, the mean and SD of each of the 17 sensors (PS1–6, EPS1, FS1–2, TS1–4, VS1, CE, CP, SE). The stable flag is not used as an input.
- **MetroPT-3 (M = 30):** non-overlapping 10-min windows; the mean and SD of each of the 15 signals over the raw samples in the window. Windows with fewer than 30 raw samples are dropped (data gaps).

LR and MLP standardise features with training-set statistics inside their pipeline. Trees use raw features. Nothing from validation or test data is used for scaling.

## 4. Splits (leakage-safe; 12 repetitions r = 0…11)
- **AI4I:** the rows form 120 **tool-life episodes**; a new episode starts where tool wear drops. Per repetition r, the episodes are shuffled with seed r and split 60/20/20 % into train/validation/test. A split is redrawn (seed r + 1000·k) until validation and test each hold ≥ 3 positives of the task. The number of redraws is logged.
- **Hydraulic:** **setting episodes** are maximal runs of consecutive cycles with the same (cooler, valve, pump, accumulator) state. Near-identical neighbouring cycles therefore never straddle a split. The same 60/20/20 % episode split rule applies.
- **MetroPT-3:** February 2020 is always training data (UCI's recommended training month; same as PM-03). The data from 1 March onward is cut into **4 blocks** at the mid-points between consecutive failures, so each block holds exactly one failure. Repetition r uses test block ⌊r/3⌋ and validation block = the (r mod 3)-th of the remaining three in time order. Training data = February + the other two blocks. 12 repetitions = all 12 ordered (test, validation) pairs. A 6 h purge is removed from the training data on each side of a test or validation block.
- The model seed of repetition r is r. Each repetition varies split and seed together (the "resampling" level). Seed alone is varied in the seed study (§7).

## 5. Models (6; tabular; Kaggle CPU)
| Code | Model | Library |
|---|---|---|
| LR | L2 logistic regression | scikit-learn |
| DT | decision tree | scikit-learn |
| RF | random forest (breiman2001rf) | scikit-learn |
| ET | extremely randomised trees (geurts2006et) | scikit-learn |
| GBM | LightGBM (ke2017lightgbm) | lightgbm |
| MLP | multilayer perceptron, 1–2 hidden layers | scikit-learn |

Reference rows (not ranked): prevalence (AUPRC of a constant score).

## 6. Equal tuning budget
Every model gets **15 random-search trials** (bergstra2012random) per task and repetition. Trials are scored on **validation AUPRC**, never on test data. The best trial's model, trained on the training part, is the final model.

The search spaces are frozen in `code/pm08.py::SPACES` together with this document. They include the class-imbalance handling: `class_weight` for LR/DT/RF/ET, `scale_pos_weight` for GBM, and random oversampling of positives for MLP, which has no class weights.

Tuning seconds are logged for every model.

## 7. Explanations and metrics
**SHAP (fixed).** Interventional Shapley values of the predicted failure probability P(y = 1 | x), relative to a background of 100 training rows (random, seed r).
- Trees (DT, RF, ET, GBM): `shap.TreeExplainer(model, background, feature_perturbation="interventional", model_output="probability")`, which is exact.
- LR, MLP: exact enumeration (`shap.ExactExplainer`) when M ≤ 10 (AI4I); otherwise `shap.PermutationExplainer` with 10 permutations, with the explainer seed fixed at 0. The same background is used.
- All of these estimate the same quantity. Additivity (Σφ + E f = f(x)) is checked, and the maximum error is logged.
- Explanation set: up to 64 test positives plus test negatives, to 128 rows in total (seed r).

**Accuracy (Q1).**
- Primary: test **AUPRC** (average precision).
- Secondary: ROC-AUC; F1 and balanced accuracy at the validation-F1-optimal threshold; Brier score.

**Faithfulness (Q2), deletion and insertion.**
- "Removing" a feature set means marginalising it over B = 16 background rows: f_S(x) = mean_b f(x_S, bg_b,¬S).
- For each explained row with |f(x) − f_∅| ≥ 0.05, features are ordered by φ_j · sign(f(x) − f_∅), descending.
- Deletion curve: h_k = s · (f after removing the top-k features − f_∅), where s = sign(f(x) − f_∅) and k = 0…M. This is in probability units and bounded.
- Insertion curve: the same with features added to the empty set.
- AUCs are taken over k/M ∈ [0, 1]: **AUC_del** (lower is better) and **AUC_ins** (higher is better). F = AUC_ins − AUC_del.
- The same is computed for 5 random orders, giving F_rand, and for the global permutation-importance order on the validation set, giving F_PI.
- **Primary: ΔF = F_SHAP − F_rand**, averaged over rows.
- Secondary: AUC_del, AUC_ins, F_SHAP − F_PI, the number of rows used, and the normalised version g_k = (f_k − f_∅)/(f(x) − f_∅) (mean and median ΔF_norm). The primary metric was changed from the normalised to the bounded version on 11 Dec 2026, after a smoke test and before any full run; see `DEVIATIONS.md` D1.

**Stability (Q3).**
- Global importance I = mean |φ| over the explanation rows, normalised to sum to 1.
- **Seed study:** for repetitions 0, 1 and 2, the tuned configuration is refitted with model seeds 100…109 on the same split. The same background, explanation rows and explainer seed are used.
- **Primary: S_seed** = mean pairwise Kendall τ_b of I over the 45 seed pairs, averaged over the 3 splits.
- Secondary:
  - top-3 Jaccard of I across seeds;
  - local stability: per row, mean pairwise Spearman of the signed φ vectors across seeds;
  - S_rep = mean pairwise τ_b of I across the 12 repetitions;
  - cross-model agreement: τ_b of I between models within a repetition.
- LR is deterministic, so its S_seed = 1 by construction. It is kept, because that stability is a real property of the model.

**Ground-truth recovery (H5).** GT@k = share of I on the ground-truth features, and precision@k of the top-k features with k = |GT|.

**Compute.** Tuning, fitting, SHAP and faithfulness seconds per job.

## 8. Statistics (fixed)
1. **Per task × model:** mean ± SD over the 12 repetitions, with a 95 % percentile-bootstrap CI (10,000 resamples of repetitions).
2. **Per task:** Friedman test over the 6 models with repetitions as blocks, then the Nemenyi post-hoc test with a critical-difference diagram (demsar2006stats). This is done for AUPRC, ΔF and (over the 3 × 45 seed-pair blocks) S_seed. Also per task: a Bayesian signed-rank test (benavoli2017bayes; `baycomp`; ROPE 0.01 AUPRC / 0.02 ΔF) of the best model against each other model.
3. **Transfer (H1–H3).**
   - A rank vector per task (mean over repetitions).
   - Synthetic-pooled ranking = mean rank over S1–S5.
   - Real-pooled ranking = mean of the MetroPT-3 rank and the mean hydraulic rank, so each real dataset has equal weight.
   - τ_b(S, R) is computed between the two pooled rankings. Its CI comes from 10,000 bootstrap resamples of repetitions within every task, with all ranks recomputed each time. The CI level is 98.33 % (Bonferroni over Q1–Q3).
   - τ̄_SR, τ̄_RR and τ̄_SS (within synthetic) are computed with the same bootstrap. The 10 × 10 task τ_b matrix is shown as a heat map.
4. **Practical consequence (Q1, key secondary).** **Selection regret**: the relative AUPRC loss on each real task when the model chosen as best on synthetic-pooled is used instead of the best model for that real task, with a bootstrap CI. It is compared with the regret of choosing by the other real dataset.
5. **Level shift (H4):** Cliff's δ (synthetic against real values) per model for ΔF and S_seed, with a bootstrap CI, Holm-corrected over the 6 models.
6. **Proxy validity (H5):** Spearman ρ between ΔF and GT@k over runs (S2–S5 × 6 models × 12 repetitions), with a bootstrap CI. Also computed within each model.
7. **Across all 10 tasks:** Friedman + Nemenyi on mean AUPRC ranks, for completeness. The 4 hydraulic tasks share one rig and the 5 AI4I tasks share one generator, so these are not 10 independent datasets. This is stated in the paper. The pooled rankings in item 3 weight datasets equally.

**Pre-specified sensitivity analyses**
- **S1, feature-count matching:** the real tasks are re-run with the 6 features of highest mutual information on that repetition's training part (M = 6, as in AI4I). This uses the full protocol, including the seed study. H4 is repeated on it.
- **S2:** H1–H3 recomputed with real-pooled = the mean over all 5 real tasks (unweighted).
- **S3:** H1–H3 recomputed excluding S1 (any failure), because it overlaps S2–S5.
- **S4:** the faithfulness threshold set to |f(x) − f_∅| ≥ 0.10 instead of 0.05.

## 9. Controls and failure handling
- The same features, splits and explanation rows are used for every model. Test data is never used for scaling, tuning, thresholds or early stopping. MLP early stopping uses an internal 10 % split of the training part.
- A job that fails is retried once. If it fails again, it is logged and counted in the report, never dropped silently.
- If the sum of the SHAP values misses f(x) − E f by more than 1e-3 on more than 5 % of rows for a model, that is reported and the explainer is checked before any analysis.

## 10. Outputs
- From Kaggle: `results/` with `runs.csv`, `seedstudy.csv`, `faith_rows/*.npz`, `phi/*.npz`, `tuning.csv`, `data_manifest.json`, `splits.json` and `SUMMARY.md`.
- Here: `RESULTS_SUMMARY.md`.
- Code: GitHub `jobinvargheset/pm08-synth-real-xai` + Zenodo DOI (template `_template_new_paper`). The repository holds download scripts and checksums only, no raw data.

## 11. Known limitations (stated in advance)
- Only 2 real datasets. The hydraulic rig is real sensor data, but its faults were induced on a lab rig, not observed in the field.
- MetroPT-3 has only 4 failures, so R1 is noisy and gets equal weight with the 4 hydraulic tasks in the pooled ranking (§8.3).
- The feature counts differ: 6 synthetic features against 30 or 34 real ones. This affects the levels (H4) more than the rankings; S1 addresses it.
- Six models give coarse τ_b values (steps of 1/15).
- SHAP is one attribution method. Deletion/insertion with marginalisation is one faithfulness operationalisation.
- AI4I S1 is a union of S2–S5 plus random failures. The AI4I failure modes come from known rules, so the synthetic tasks are expected to be easier. Measuring by how much is part of the answer.
