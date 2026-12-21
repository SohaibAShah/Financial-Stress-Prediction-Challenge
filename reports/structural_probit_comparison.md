# Post-Competition Analysis: Pure ML Ensemble (#21) vs. 7-Factor Structural Probit (#4)

> **Our Final Result (`SohaibAShah`)**: **Rank #21 of 204** — Public LB **`0.74120836`** (`LL 0.226190247`, `AUC 0.923248414`) | Private LB **`0.734375074`** (`LL 0.231298177`, `AUC 0.919042336`), 85 submissions.  
> **Reference Solution (`josetseph` / Team JIGL)**: **Rank #4 of 204** — Public LB **`0.744516108`** (`LL 0.223711`, `AUC 0.925267`) | Private LB **`0.735737736`** (`LL 0.230235`, `AUC 0.919769`), 18 submissions.  
> **Reference Repository**: [josetseph/Zindi-Financial-Stress-Prediction-Challenge](https://github.com/josetseph/Zindi-Financial-Stress-Prediction-Challenge)

---

## 1. Overview of the Two Paradigms

After the competition closed, comparing our solution against Team JIGL's #4 private leaderboard write-up reveals a striking structural contrast between **general-purpose tabular ML** and **reverse-engineering the synthetic data-generating process (DGP)**:

| Dimension | Our Solution (`SohaibAShah`, #21) | Team JIGL (`josetseph`, #4) |
| :--- | :--- | :--- |
| **Core Paradigm** | Multi-architecture ML/DL ensemble (`GBDTs + Neural Nets + TabICL + TabDPT + Logit Stacking`) | Deterministic 7-factor structural probit $\Phi((S + c)/0.35)$ |
| **Feature Count** | 250–390+ engineered features (slopes, block ratios, shocks, interactions) | 7 exact risk factors |
| **Link Function** | Logistic ($\sigma(z)$) in logit-space stacking | Gaussian CDF / Probit ($\Phi(z)$) |
| **Calibration** | Global test-prior shift ($\mu^* = 0.15235$) + empirical temperature ($\gamma^* = 0.98217$) | Per-snapshot 99th-percentile capping, z-scoring, and exact 15% intercept (`brentq`) |
| **Public LB** | `0.74120836` (`LL 0.226190247`, `AUC 0.923248414`) | `0.744516108` (`LL 0.223711`, `AUC 0.925267`) |
| **Private LB** | `0.734375074` (`LL 0.231298177`, `AUC 0.919042336`) | `0.735737736` (`LL 0.230235`, `AUC 0.919769`) |

---

## 2. Why the 7-Factor Structural Probit Outperformed Pure ML

1. **Exact Match to the Synthetic DGP**:
   - The dataset labels (`liquidity_stress_next_30d`) behave as the **top 15% per monthly snapshot** of a 7-factor weighted score plus Gaussian noise ($\sigma \approx 0.35$):
     - `balance_drop` (`5/20`), `income_drop` (`3/20`), `withdraw_ratio` (`3/20`), `bill_ratio` (`2/20`), `outflow_inflow_ratio` (`4/20`), `balance_volatility` (`2/20`), `inactivity` (`1/20`).
   - Even Team JIGL's own 9-model, 10-seed ML ensemble (`CatBoost + FT-Transformer + EBM + EBM-nets`) only reached `0.741800744` Public LB (`0.73859` OOF) — very close to our `0.74120836` Public LB — because tree splits and deep tabular nets approximate a smooth 7-feature linear probit with step-function and high-dimensional variance.
2. **Probit ($\Phi$) vs. Logit ($\sigma$)**:
   - Because the latent label noise is Gaussian rather than logistic, `norm.cdf` models the tail probabilities more accurately than logistic `expit`.
3. **99th-Percentile Capping & Per-Snapshot Calibration**:
   - Capping each factor at its 99th percentile across `train + test` prevents outliers from skewing the linear index, and solving `mean(Phi) = 0.15` within each monthly snapshot (4 train / 3 test rows per customer) removes cross-month distribution drift.

---

## 3. Key Takeaway

- **Without any DGP reverse-engineering or test-row-order assumptions**, our pure ML + Tabular Foundation Model (`TabICL` / `TabDPT`) + logit-stacking pipeline achieved **Rank #21 of 204** (`0.734375074` Private LB, `0.74120836` Public LB), essentially matching the ceiling of standard ML ensembles on this dataset (`~0.741–0.742` Public LB).
- Recognizing when a tabular problem is governed by a low-dimensional structural formula (and testing linear/probit baselines alongside GBDTs/foundation models) is the primary lesson for future competitions.
