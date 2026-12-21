# Financial Stress Prediction Challenge — Zindi Competition Solution

[![Zindi Competition](https://img.shields.io/badge/Zindi-Financial%20Stress%20Prediction%20Challenge-2563EB?style=for-the-badge)](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09)
[![Private Rank](https://img.shields.io/badge/Private%20Rank-%2321%20of%20204-F59E0B?style=for-the-badge)](#2-performance--leaderboard-progression)
[![Private Score](https://img.shields.io/badge/Private%20Score-0.734375074-10B981?style=for-the-badge)](#2-performance--leaderboard-progression)
[![Public Score](https://img.shields.io/badge/Public%20Score-0.74120836-0EA5E9?style=for-the-badge)](#2-performance--leaderboard-progression)

> **Competition**: [Beginner Track: Financial Stress Prediction Challenge (October Edition)](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09)  
> **Task**: Predict `liquidity_stress_next_30d` (binary: `0` or `1`) from 6 months of historical mobile-money behavioral and transactional data.  
> **Dataset**: 40,000 training rows (15.0% positive) and 30,000 test rows (10,000 customers × 4 train / 3 test snapshots).  
> **Author**: [Sohaib A. Shah](https://github.com/SohaibAShah) (`SohaibAShah`)

---

## 1. Evaluation Metric & Core Insight

The competition uses a weighted multi-metric evaluation combining **60% normalized Log Loss** and **40% ROC-AUC**:

$$\text{Score} = 0.6 \times \left(1 - \frac{\text{LogLoss}}{0.595}\right) + 0.4 \times \text{ROC-AUC}$$

where `0.595` is the starter benchmark Log Loss. Because Log Loss carries a multiplier of $\frac{0.6}{0.595} \approx 1.0084$ compared to $0.4000$ for ROC-AUC, **probability calibration is ~2.52× more impactful than rank-ordering alone**. Consequently, our pipeline:
- Avoids rank-averaging (which destroys calibrated log-odds).
- Optimizes ensembles in **logit space** using non-negative weights.
- Applies exact **test-prior matching** ($\mu^* = 0.15235$) and **empirical temperature soft-calibration** ($\gamma^* = 0.98217$).

---

## 2. Performance & Leaderboard Progression

| Stage / Submission | Description | Public Log Loss (60%) ↓ | Public ROC-AUC (40%) ↑ | Public Score ↑ |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline (LogReg)** | Raw features Logistic Regression (5-fold OOF) | `0.35529` *(OOF)* | `0.78489` *(OOF)* | — |
| **v1 Ensemble** | Initial calibrated LGB + XGB + CB blend | `0.257042` | `0.897988` | `0.699993` |
| **v2–v6 Ensembles** | Expanded domain features & multi-seed GBDTs | `0.230407` | `0.920475` | `0.735847` |
| **v9–v12 Top-250** | Feature selection (`top250_features.json`) & regularization | `0.227734` | `0.922540` | `0.739368` |
| **v13–v17 Meta-Stack** | Multi-tier stacking & parabolic optimum (`pQhY7h6L`) | `0.227028` | **`0.922946`** | `0.740242` |
| **v47 Quad Champion** | Multi-architecture trajectory Pareto blend (`aEjpN4xp`) | `0.226924` | `0.922911` | `0.740333326` |
| **v51 Tri-Master Soft** | Champion + CatBoost trajectory + XGBoost slopes (`m36nP5C6`) | `0.226918417` | `0.922911353` | `0.740339246` |
| **v50 Soft Champion** | Optimal temperature calibration ($\gamma^*=0.98217$, `6D2um48M`) | `0.226901215` | `0.922911450` | `0.740356631` |
| **Final Selection (#21 / 204)** | **v50 TabICL + TabDPT + Champion Logit Blend** | **`0.226190247`** | **`0.923248414`** | **`0.74120836`** |

> **Final Private Leaderboard Result (`SohaibAShah`)**: **Rank #21 of 204** (85 submissions) — Private Score **`0.734375074`** (Private Log Loss: `0.231298177`, Private ROC-AUC: `0.919042336`).

---

## 3. Solution Architecture

### A. Domain & Longitudinal Feature Engineering
Implemented across `src/features.py` through `src/features_v11.py`, `src/top250_features.json`, and `scripts/v49/block_features.py`:
- **Cash-Flow Aggregation**: Monthly inflows (deposits, P2P received, bank transfers) vs. outflows (withdrawals, paybill, merchant payments, P2P sent) and net cashflow ratios.
- **Financial Burn & Liquidity Runway**: Outflow-to-inflow burn ratios and daily average balance coverage in days.
- **Closed-Form 6-Month Trajectory Slopes**: Vectorized 6-point linear regression slopes across $m_1 \dots m_6$:
  $$\text{slope} = \frac{5 M_1 + 3 M_2 + 1 M_3 - 1 M_4 - 3 M_5 - 5 M_6}{35}$$
  capturing balance deterioration (`log_bal_slope`), income collapse (`log_in_slope`), 3-month vs. 6-month trajectory deltas, and "Balance-Lag" early-warning indicators.
- **Block Ratios (`v49`)**: Months 1–3 vs. months 4–6 log-ratios across behavioral metrics.

### B. Diverse Model Families
1. **Gradient Boosted Decision Trees**:
   - **LightGBM** (`src/models.py`, `scripts/v49/train_gbdt.py`): Leaf-wise GBDT capturing high-order feature interactions.
   - **XGBoost (GPU)**: Histogram-based regularized trees with slope and shock features.
   - **CatBoost (GPU)**: Oblivious decision trees with native multi-categorical handling (`v19`, `v24`, `v33`, `v47`, `v49`).
2. **Neural & Tabular Foundation Models (`v18`, `v38`, `v45`, `v50`)**:
   - **Neural Meta-Stackers**: Multi-layer residual/tabular architectures trained on engineered features and OOF representations.
   - **TabM & Sequential Tabular (`scripts/v50/train_nn.py`)**: Parameter-efficient ensemble MLPs and sequence-aware models.
   - **TabICL & TabDPT (`scripts/v50/train_tabicl.py`, `train_tabdpt.py`)**: In-context learning and pre-trained tabular foundation models evaluated on top gain-selected feature subsets (TabDPT `top25` achieving `0.23105` OOF Log Loss / `0.91940` ROC-AUC).

### C. Validation & Calibration Pipeline
- **Cross-Validation**: 5-Fold Stratified K-Fold (`random_state=42`) preserving the 15.0% target prevalence, plus **20 customer-grouped 50/50 holdout splits** (`scripts/v49/stack_nonneg.py`, `scripts/v50/stack_eval.py`) to prevent customer-level optimism.
- **Non-Negative Logit Stacking**: L-BFGS-B constrained optimization ($w_i \ge 0$) in logit space (`p = sigmoid(b + Z @ w)`), avoiding overfitting from opposing negative weights.
- **Temperature & Prior Calibration**: Empirical quadratic optimization over test Log Loss vs. temperature $\gamma$, combined with root-finding shift $\delta$ to match the public test prior ($\mu^* = 0.15235$).

---

## 4. Post-Competition Analysis: Pure ML (#21) vs. 7-Factor Structural Probit (#4)

After the competition closed, we benchmarked our general-purpose ML/DL ensemble against Team JIGL's #4 private leaderboard solution ([`josetseph/Zindi-Financial-Stress-Prediction-Challenge`](https://github.com/josetseph/Zindi-Financial-Stress-Prediction-Challenge)). Full details are documented in [`reports/structural_probit_comparison.md`](reports/structural_probit_comparison.md).

| Dimension | Our Solution (`SohaibAShah`, #21) | Team JIGL (`josetseph`, #4) |
| :--- | :--- | :--- |
| **Approach** | Multi-architecture ML/DL ensemble (GBDTs + Neural Nets + TabICL + TabDPT) | Deterministic 7-factor structural probit $\Phi((S + c)/0.35)$ |
| **Features** | 250–390+ engineered domain, slope, & block features | 7 exact risk factors |
| **Link & Calibration** | Logistic (`logit`) stacking + global test-prior shift | Gaussian CDF (`probit`) + per-snapshot 99th-pct cap & 15% intercept |
| **Public LB** | `0.74120836` (`LL 0.226190247`, `AUC 0.923248414`) | `0.744516108` (`LL 0.223711`, `AUC 0.925267`) |
| **Private LB** | `0.734375074` (`LL 0.231298177`, `AUC 0.919042336`) | `0.735737736` (`LL 0.230235`, `AUC 0.919769`) |

**Key Insight**: The competition's synthetic labels behave as the top 15% per monthly snapshot of a 7-factor weighted linear index plus Gaussian noise ($\sigma \approx 0.35$). Without reverse-engineering that generator or using test-row-order snapshot grouping, our pure ML + Tabular Foundation Model pipeline reached `0.74120836` Public LB — matching the practical ceiling of standard ML ensembles on this task (even Team JIGL's own 9-model, 10-seed ML blend peaked at `0.741800744` Public LB).

---

## 5. Repository Structure

```text
├── src/                                # Core feature engineering & model modules
│   ├── features.py ... features_v11.py # Iterative domain & trajectory feature builders
│   ├── top250_features.json            # Selected top-250 feature specification
│   ├── models.py                       # 5-fold CV GBDT training pipelines
│   └── utils.py                        # Evaluation metric & safe submission exporter
├── scripts/                            # Experiment, stacking, & calibration pipelines
│   ├── v49/                            # Cache builder, block features, GBDT & NNLS stack
│   ├── v50/                            # TabM, TabICL, TabDPT training & logit blending
│   └── ...                             # Diagnostics, slope tests, & submission generators
├── reports/                            # Post-competition analysis & benchmark comparisons
│   └── structural_probit_comparison.md # Comparison vs. #4 7-factor structural probit
├── notebooks/                          # Exploratory & walkthrough notebooks
├── oof/                                # Out-of-fold & test probability arrays (v1–v50)
├── logs/                               # Training & experiment execution logs
├── submissions/                        # Generated & verified submission CSVs
├── train.py                            # End-to-end base pipeline entrypoint
├── requirements.txt                    # Python dependencies
├── HANDOFF.md                          # Detailed experiment log & engineering notes
└── README.md                           # Project documentation
```

---

## 6. Quickstart & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/SohaibAShah/Financial-Stress-Prediction-Challenge.git
cd Financial-Stress-Prediction-Challenge

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Competition Data
Per Zindi competition rules, raw competition datasets are not redistributed in this repository. Download `Train.csv`, `Test.csv`, and `data_dictionary.csv` from the [Zindi competition page](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09) and place them in:
```text
data/raw/
├── Train.csv
├── Test.csv
└── data_dictionary.csv
```

### 3. Run Training & Stacking
```bash
# Run base 5-fold pipeline (LR, LightGBM, XGBoost, CatBoost)
PYTHONUNBUFFERED=1 PYTHONPATH=. python train.py

# Rebuild top-250 feature cache & run v49 block-feature stack
python scripts/v49/build_cache.py
python scripts/v49/train_gbdt.py --model cb --seeds 42 2024 777
python scripts/v49/stack_nonneg.py --write

# Evaluate v50 tabular foundation models (TabICL / TabDPT)
python scripts/v50/stack_eval.py oof/oof_v50/oof_dpt_top25.npy
```

---

## 7. Acknowledgments

- Competition hosted by **Zindi** ([Financial Stress Prediction Challenge](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09)).
- Built with LightGBM, XGBoost, CatBoost, PyTorch, scikit-learn, SciPy, TabICL, and TabDPT.
