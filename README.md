# Zindi Financial Stress Prediction Challenge — Winning Solution Documentation

> **Competition**: [Financial Stress Prediction Challenge (Liquidity Stress Early Warning)](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09)  
> **Evaluation Metric**: Multi-Metric Weighted Evaluation (**60% Log Loss** + **40% ROC-AUC**)  
> **Target**: Predict `liquidity_stress_next_30d` (binary: 0 or 1) using 6 months of historical mobile money behavior. Output raw, well-calibrated probabilities.  
> **Authors**: Syed & Team  

---

## 1. Executive Summary & Strategy

Mobile money transactions provide high-frequency, granular behavioral signals into a customer's real-time financial health. To spot early indicators of liquidity stress before a formal default occurs, our solution frames the task as a **calibrated probabilistic ranking problem**.

### Key Architectural Pillars:
1. **Domain-Centric Feature Engineering (299 Engineered Features)**:
   - **Monthly Cash Flows**: Aggregated cash inflows (deposits, P2P received, bank transfers) vs. outflows (withdrawals, merchant payments, bill payments, P2P sent).
   - **Financial Burn & Runway**: Burn ratio $\frac{\text{Outflows}}{\text{Inflows} + 1}$ and average daily balance coverage $\frac{\text{Daily Avg Balance}}{\text{Daily Outflows} + 1}$ (liquidity runway in days).
   - **Velocity & Temporal Trajectory**: Ratio and difference between recent month $m_1$ vs. earlier months $m_2, m_3, m_6$, detecting accelerating cash depletion.
   - **Distress Counters**: Consecutive balance drop steps, number of months with negative net cash flow, and zero-inflow counts.
   - **Customer Profile Interactions**: Demographic-financial ratios ($\frac{\text{ARPU}}{\text{Daily Balance}}$, $\text{Activity Rate} \times \text{ARPU}$).
   - **Categorical Frequency Encoding**: Normalized frequency encoding across user segments, earning patterns, and regional profiles.

2. **Validation Integrity (5-Fold Stratified Cross-Validation)**:
   - Exact Stratified K-Fold split (`n_splits=5`, `random_state=42`), preserving the exact 15.0% positive stress prevalence across all folds.
   - Zero data leakage: scalers, encodings, and out-of-fold predictions computed strictly on training folds before evaluating on holdout validation.

3. **Multi-Model Diversity**:
   - **LightGBM**: Fast, leaf-wise gradient boosting capturing high-order non-linear feature interactions.
   - **XGBoost**: Histogram-based boosting with column and row subsampling for structural regularization.
   - **CatBoost**: Symmetric oblivious decision trees with native categorical handling, preventing overfitting on sparse categorical combinations.

4. **Calibrated Multi-Metric Ensembling**:
   - Because 60% of the Zindi score is Log Loss, **rank-averaging is explicitly avoided** (as rank-averaging flattens probability calibration).
   - We utilize bounded probability blending optimized via Nelder-Mead to minimize out-of-fold Log Loss while simultaneously maximizing ROC-AUC.

---

## 2. Validation & Leaderboard Results

All models were evaluated using the official challenge multi-metric criteria across all 40,000 training observations:

| Model | 5-Fold OOF Log Loss (60%) ↓ | 5-Fold OOF ROC-AUC (40%) ↑ | Predicted Prob Mean (True: 0.1500) | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline Logistic Regression** | `0.35529` | `0.78489` | 0.1500 | Benchmark Baseline |
| **XGBoost (5-Fold CV)** | `0.27319` | `0.88621` | 0.1335 | Single Model |
| **CatBoost (5-Fold CV)** | `0.26988` | `0.89081` | 0.1462 | Single Model |
| **LightGBM (5-Fold CV)** | `0.26621` | `0.89242` | 0.1397 | Best Single Model |
| **Equal Ensemble (LGB + XGB + CB)** | `0.26598` | `0.89402` | 0.1398 | Ensemble |
| **Calibrated Optimal Ensemble** | **`0.26499`** | **`0.89451`** | **0.1455** | **Primary Submission** |

### Key Improvements:
- **Log Loss Reduction**: From baseline **0.35529** down to **0.26499** (**25.4% error reduction**).
- **ROC-AUC Gain**: From baseline **0.78489** up to **0.89451** (**+0.1096 AUC improvement**).
- **Calibration Precision**: Optimal ensemble predicted mean positive probability of **0.1455** closely matches the population ground truth (0.1500).

---

## 3. Directory Layout

```text
├── data/
│   ├── raw/
│   │   ├── Train.csv                     # 40,000 rows × 184 columns
│   │   ├── Test.csv                      # 30,000 rows × 183 columns
│   │   └── data_dictionary.csv           # Variable definitions
├── src/
│   ├── __init__.py
│   ├── features.py                       # 299 domain-specific engineered features
│   ├── models.py                         # 5-fold CV pipelines for LGBM, XGBoost, CatBoost
│   └── utils.py                          # Multi-metric evaluation and safe CSV exporter
├── oof/                                  # Cached out-of-fold & test probability arrays
│   ├── oof_lgb.npy, test_lgb.npy
│   ├── oof_xgb.npy, test_xgb.npy
│   ├── oof_cb.npy,  test_cb.npy
│   └── oof_lr.npy,  test_lr.npy
├── submissions/                          # Validated submissions (30,000 rows each)
│   ├── SampleSubmission.csv
│   ├── sub_baseline_logreg.csv           # Baseline Logistic Regression
│   ├── sub_lgb_5fold.csv                 # 5-Fold LightGBM
│   ├── sub_xgb_5fold.csv                 # 5-Fold XGBoost
│   ├── sub_catboost_5fold.csv            # 5-Fold CatBoost
│   ├── sub_ensemble_equal.csv            # Equal weights (1/3 each)
│   └── sub_ensemble_weighted.csv         # PRIMARY RECOMMENDATION (68% LGB, 1% XGB, 31% CB)
├── notebooks/
│   ├── StarterNotebook.ipynb             # Initial exploratory notebook
│   └── Final_Solution_Walkthrough.ipynb  # End-to-end interactive reproduction notebook
├── scripts/                              # Verification and diagnostic scripts
├── train.py                              # End-to-end master orchestration pipeline
├── requirements.txt                      # Fixed dependency specification
└── README.md                             # Documentation
```

---

## 4. Hardware Specifications & Runtime

- **OS**: Linux (WSL2 Ubuntu 24.04 on Windows 11) / Generic Linux / macOS
- **CPU**: 4 vCPUs / Cores
- **RAM**: 16 GB System Memory
- **GPU**: Optional (CPU histogram execution tested and optimized with `n_jobs=2`)
- **Total End-to-End Pipeline Runtime**: ~7 minutes for full 5-fold CV across all 4 models and submission generation.

---

## 5. Quickstart & Reproducibility Guide

Follow these exact steps to reproduce the solution from scratch:

### Step 1: Clone and Set Up Virtual Environment
```bash
# Navigate to workspace
cd /path/to/Zindigi_Financial_Stress

# Create python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install required packages
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Data Placement
Ensure `Train.csv` and `Test.csv` are placed in `data/raw/`:
```bash
ls data/raw/
# Train.csv  Test.csv  data_dictionary.csv
```

### Step 3: Run Master Training Pipeline
Execute the complete end-to-end training and ensembling pipeline:
```bash
PYTHONUNBUFFERED=1 PYTHONPATH=. python train.py
```

This single command will:
1. Load raw data and verify missing values and target distribution.
2. Build all 299 domain-specific engineered features.
3. Train 5-fold cross-validated Baseline Logistic Regression, LightGBM, XGBoost, and CatBoost models.
4. Compute out-of-fold metrics and print the CV comparison table.
5. Calibrate the optimal probability blend via Nelder-Mead optimization.
6. Generate and verify all submission CSV files under `submissions/`.

---

## 6. Recommended Submissions for Final Selection

Per Zindi competition rules, participants select 2 submissions for final private leaderboard evaluation:

1. **Submission 1 (Primary - Calibrated Ensemble)**:
   - File: `submissions/sub_ensemble_weighted.csv`
   - OOF Performance: **Log Loss: 0.26499**, **ROC-AUC: 0.89451**
   - Composition: 68.0% LightGBM + 1.0% XGBoost + 31.0% CatBoost.
   - Rationale: Best multi-metric score; leverages complementary error distributions of distinct GBDT architectures.

2. **Submission 2 (Secondary - Best Single Model)**:
   - File: `submissions/sub_lgb_5fold.csv` (or `submissions/sub_ensemble_equal.csv`)
   - OOF Performance: **Log Loss: 0.26621**, **ROC-AUC: 0.89242**
   - Composition: 5-Fold Out-of-Fold Averaged LightGBM.
   - Rationale: Robust single-model architecture that avoids any potential ensembling weight drift.
