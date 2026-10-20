# HANDOFF - Zindi Financial / Liquidity Stress Prediction (Zindigi)

Last updated 2026-10-20. Read this, then `scripts/cv_harness.py` and `runs/*/record.json`.

## Goal
Zindi challenge: predict the probability that a mobile-money customer has liquidity stress in the next 30 days (`liquidity_stress_next_30d`).
40,000 train rows (15% positive), 30,000 test rows, 183 features (6 months of monthly transaction aggregates + profile). Submission = `ID,Target` with **probabilities only**.
**Metric (verified from the Evaluation text, 2026-10-20): 60% Log Loss + 40% ROC-AUC**, each normalised so higher is better, weighted average. **Leaderboard formula, solved 2026-10-20 from five visible rows (fits to 7 decimals): score = 0.6 * (1 - LogLoss/0.595) + 0.4 * AUC**; 0.595 = the starter notebook's log loss. So 0.01 of log loss is worth 0.0101 score and 0.01 of AUC only 0.0040 (log loss is 2.5x more valuable per unit). The harness 'proxy' column is exactly this formula.
Submissions: 2 of 200 used (2026-10-20). **First public result: score 0.699993 (log loss 0.257042, AUC 0.897988), rank 34.** Rank 1: 0.741339 (log loss 0.226239, AUC 0.923699); ranks 1-4 cluster at log loss 0.2262-0.2273 and AUC 0.9232-0.9237, so a specific signal we do not yet have separates us (gap 0.0413 score = 75% log loss + 25% AUC). The submitted file was `submissions/sub_ensemble_equal_calibrated.csv` (user confirmed). Its public log loss 0.2570 / AUC 0.8980 beat the CV estimate 0.2628 / 0.8940, plausibly because test predictions average five fold models.

## State
- Data checks: no duplicates, no nulls, no ID/row-order leak; train and test are indistinguishable (adversarial AUC 0.499), so cross-validation is trustworthy.
- Models built earlier (OOF, 5-fold, early stopping on the scored fold, so mildly optimistic): LightGBM 0.2662/0.8924, XGBoost 0.2732/0.8862 (CPU settings), CatBoost 0.2699/0.8908, equal blend 0.2660/0.8940. Logistic regression 0.355/0.785.
- **Honest harness results (LightGBM, 3 repeats x 5 folds, single-repeat mean +/- std):** engineered (299 features) log loss 0.2676 +/- 0.0013, AUC 0.8912 +/- 0.0020; raw (183) log loss 0.2773 +/- 0.0003, AUC 0.8818 +/- 0.0006. Engineered features help by about 0.010 log loss and 0.009 AUC (several times the noise). Repeat-averaged OOF: engineered 0.2632 / 0.8962 (calibrated 0.2609), raw 0.2725 / 0.8882 (calibrated 0.2678). Records in `runs/`. Earlier single-run numbers (e.g. LightGBM 0.2662 / 0.8924) used early stopping on the scored fold and are about 0.001 optimistic.
- Engineered features (299) also beat raw (183) on a single holdout: log loss 0.2651 vs 0.2705, AUC 0.8930 vs 0.8890.
- Models are under-confident: logit-scale calibration slope about 1.20 (stable across folds); cross-fitted Platt scaling improves the blend's OOF log loss 0.2660 -> 0.2628 with AUC unchanged (AUC is rank-only).
- Prepared files in `submissions/` (not yet submitted): `sub_probe_constant_0150.csv` (constant 0.15, to learn the normalisation) and `sub_ensemble_equal_calibrated.csv` (calibrated blend). Each has a `.json` provenance record. Older files from the first session are uncalibrated.

## Run it
- Env: `.venv` inside the project (python 3.11; LightGBM, XGBoost, CatBoost, sklearn). `requirements.txt` is unpinned.
- Data: `data/raw/{Train,Test}.csv` (gitignored; from the Zindi page).
- Honest CV: `.venv/bin/python scripts/cv_harness.py --name <run> --features engineered|raw --repeats 3 --folds 5` -> `runs/<run>_<time>/record.json` (+ oof.npy, test.npy). Early stopping uses an inner split; mean +/- std over repeats gives the noise level (differences smaller than it are not real).
- Rebuild the prepared submissions: `.venv/bin/python scripts/make_calibrated_submission.py` (refuses to overwrite).
- The older pipeline `train.py` + `src/` trains LR/LGB/XGB/CatBoost (5-fold) and writes `oof/` and `submissions/`.

## Feature set v2 (2026-10-20): the main lever so far
Found by ablation: standard fintech ratio families (average ticket size, concentration, transactions per counterparty) HURT; smooth models are far worse than trees (log-scaled LR 0.333/0.813, MLP 0.343/0.810), so the signal is threshold-like in the *shape* of the six-month trajectory. `src/features_v2.py` adds 150 scale-free row-wise features: month-to-month log ratios, slope/curvature, drawdown, argmin/argmax for balance, inflow and outflow; log(balance) vs log(flows); net flow / outflow / inflow relative to balance; balance change and its residual against the month's net flow; runway. Honest harness (`runs/lgb_v2_v1_*`, 3 x 5 folds): single repeat log loss 0.24757 +/- 0.00033, AUC 0.90820 +/- 0.00033 (engineered set: 0.2676 / 0.8912; raw: 0.2773 / 0.8818); repeat-averaged OOF 0.24471 / 0.91083, calibrated 0.24419. Best iteration only about 220 (range 138-323): the model overfits early, so regularisation / lower learning rate / feature pruning are the next knobs.
**Submitted 2026-10-20 (user): `submissions/sub_lgb_v2_calibrated.csv` -> public score 0.726457 (log loss 0.237725, AUC 0.915449), rank 22.** (OOF estimate was 0.718; leaderboard ran 0.008 above OOF, the first submission also ran 0.007 above.) Gap to rank 1 (0.741339): 0.0149. Earlier note: `submissions/sub_lgb_v2_calibrated.csv` (calibrator slope 1.07; estimated leaderboard score about 0.718 from OOF, the previous submission scored about +0.007 above its OOF estimate). Remaining gap to rank 1 (0.7413): about 0.02-0.03 score.

## Reproducibility
Seeds: `--seed` (default 42) drives the outer fold splits (seed+repeat), the inner early-stopping split and every LightGBM model (`random_state`); the calibration folds use `random_state=7`. Verified 2026-10-20: rerunning the same configuration gives bit-identical OOF and test predictions, also with 1 thread instead of 3 (LightGBM 4.x, this machine). Cross-machine or cross-version identity is not guaranteed; the record stores package versions. Exploration scripts outside the repo used fixed fold seeds but are not provenance-grade.

## Rules (do not break)
- Provenance: every result records code commit, data hash and seed (the harness does). Report only runs that match the current code and data.
- Never use class weights or `scale_pos_weight`; train for ranking, then calibrate monotonically for log loss.
- Do not commit data (Zindi rules). Check `git status` and file times before editing: several sessions have worked here.
- Ask the user before submitting on Zindi (submissions go through the web page).

## Next steps (suggested)
1. User submits the constant probe and the calibrated blend; the two public scores reveal the normalisation (solve 0.6*N(logloss)+0.4*AUC).
2. Run the harness on raw vs engineered, then more models (XGBoost/CatBoost with higher tree caps), average seeds, calibrate once on the final blend.
3. Look for the multi-feature structure (univariate AUC at most 0.57 but joint 0.89): balance trajectories vs outflows, interaction screening.
