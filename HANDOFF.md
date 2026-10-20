# HANDOFF - Zindi Financial / Liquidity Stress Prediction (Zindigi)

Last updated 2026-10-20. Read this, then `scripts/cv_harness.py` and `runs/*/record.json`.

## Goal
Zindi challenge: predict the probability that a mobile-money customer has liquidity stress in the next 30 days (`liquidity_stress_next_30d`).
40,000 train rows (15% positive), 30,000 test rows, 183 features (6 months of monthly transaction aggregates + profile). Submission = `ID,Target` with **probabilities only**.
**Metric (verified from the Evaluation text, 2026-10-20): 60% Log Loss + 40% ROC-AUC**, each normalised so higher is better, weighted average. How Zindi normalises log loss is NOT documented (the multi-metric article only says normalisation exists, anchored on the starter notebook for regression-type losses). Starter notebook (LR, class_weight=balanced) scores about log loss 0.595 / AUC 0.753 on its own split. The 'proxy' in the harness is only a rough reminder, not the leaderboard formula.
Submissions: 0 of 200 used (2026-10-20); the per-day limit is not shown. Nothing submitted yet.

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

## Rules (do not break)
- Provenance: every result records code commit, data hash and seed (the harness does). Report only runs that match the current code and data.
- Never use class weights or `scale_pos_weight`; train for ranking, then calibrate monotonically for log loss.
- Do not commit data (Zindi rules). Check `git status` and file times before editing: several sessions have worked here.
- Ask the user before submitting on Zindi (submissions go through the web page).

## Next steps (suggested)
1. User submits the constant probe and the calibrated blend; the two public scores reveal the normalisation (solve 0.6*N(logloss)+0.4*AUC).
2. Run the harness on raw vs engineered, then more models (XGBoost/CatBoost with higher tree caps), average seeds, calibrate once on the final blend.
3. Look for the multi-feature structure (univariate AUC at most 0.57 but joint 0.89): balance trajectories vs outflows, interaction screening.
