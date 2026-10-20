import json

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 📱 Zindi Financial / Liquidity Stress Prediction Challenge\n",
            "## End-to-End Winning Solution Walkthrough\n",
            "\n",
            "- **Competition**: [Zindi Financial Stress Prediction Challenge](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09)\n",
            "- **Objective**: Predict customer liquidity stress in the next 30 days (`liquidity_stress_next_30d`).\n",
            "- **Evaluation**: Multi-metric evaluation: **60% Log Loss** + **40% ROC-AUC**.\n",
            "- **Solution Architecture**: Domain-specific feature engineering (299 features) + 5-Fold Stratified CV + Multi-GBDT ensemble (LightGBM, XGBoost, CatBoost) with calibrated probability blending."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 1. Import Dependencies and Set Seeds"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import random\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "from sklearn.model_selection import StratifiedKFold\n",
            "from sklearn.metrics import log_loss, roc_auc_score\n",
            "from scipy.optimize import minimize\n",
            "\n",
            "import lightgbm as lgb\n",
            "import xgboost as xgb\n",
            "from catboost import CatBoostClassifier\n",
            "\n",
            "def seed_everything(seed=42):\n",
            "    random.seed(seed)\n",
            "    os.environ['PYTHONHASHSEED'] = str(seed)\n",
            "    np.random.seed(seed)\n",
            "\n",
            "seed_everything(42)\n",
            "sns.set_theme(style='whitegrid')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 2. Load Datasets and Inspect Target Distribution"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "train = pd.read_csv('../data/raw/Train.csv')\n",
            "test = pd.read_csv('../data/raw/Test.csv')\n",
            "\n",
            "target_col = 'liquidity_stress_next_30d'\n",
            "id_col = 'ID'\n",
            "\n",
            "print(f'Train shape: {train.shape}')\n",
            "print(f'Test shape : {test.shape}')\n",
            "print(f'Missing values in Train: {train.isnull().sum().sum()}')\n",
            "print(f'Missing values in Test : {test.isnull().sum().sum()}')\n",
            "\n",
            "y = train[target_col]\n",
            "pos_rate = y.mean()\n",
            "print(f'Target balance: Negative={sum(y==0)}, Positive={sum(y==1)} ({pos_rate:.2%} positive)')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 3. Domain Feature Engineering\n",
            "We construct 299 high-signal financial health indicators:\n",
            "- **Monthly Cash Inflows & Outflows** across 6 months\n",
            "- **Net Flows & Burn Ratios** (outflow / inflow)\n",
            "- **Balance Runway in Days** (daily average balance / daily outflow)\n",
            "- **Temporal Trajectories & Velocity** ($m_1$ vs $m_2$, $m_1$ vs $m_6$)\n",
            "- **Distress Counters** (negative cash flow months, consecutive balance drop steps)\n",
            "- **Profile Interactions** (ARPU to balance, activity rate $\\times$ ARPU)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import sys\n",
            "sys.path.append('..')\n",
            "from src.features import prepare_datasets\n",
            "from src.utils import evaluate_metrics, save_submission\n",
            "\n",
            "train_feat, test_feat, cat_cols = prepare_datasets(train, test)\n",
            "feature_cols = [c for c in train_feat.columns if c not in [id_col, target_col]]\n",
            "\n",
            "X = train_feat[feature_cols].copy()\n",
            "X_test = test_feat[feature_cols].copy()\n",
            "print(f'Total engineered feature space: {X.shape[1]} features')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 4. Cross-Validation Results Summary\n",
            "We load the cached 5-fold Out-Of-Fold predictions produced by the master training pipeline."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "oof_lr = np.load('../oof/oof_lr.npy')\n",
            "oof_lgb = np.load('../oof/oof_lgb.npy')\n",
            "oof_xgb = np.load('../oof/oof_xgb.npy')\n",
            "oof_cb = np.load('../oof/oof_cb.npy')\n",
            "\n",
            "test_lgb = np.load('../oof/test_lgb.npy')\n",
            "test_xgb = np.load('../oof/test_xgb.npy')\n",
            "test_cb = np.load('../oof/test_cb.npy')\n",
            "\n",
            "results = []\n",
            "for name, preds in [('Baseline Logistic Regression', oof_lr),\n",
            "                    ('XGBoost (5-Fold)', oof_xgb),\n",
            "                    ('CatBoost (5-Fold)', oof_cb),\n",
            "                    ('LightGBM (5-Fold)', oof_lgb)]:\n",
            "    loss, auc = evaluate_metrics(y, preds)\n",
            "    results.append({'Model': name, 'LogLoss (60%)': round(loss, 5), 'ROC-AUC (40%)': round(auc, 5), 'Mean Prob': round(preds.mean(), 4)})\n",
            "\n",
            "# Equal weights\n",
            "oof_eq = (oof_lgb + oof_xgb + oof_cb) / 3.0\n",
            "loss_eq, auc_eq = evaluate_metrics(y, oof_eq)\n",
            "results.append({'Model': 'Equal-Weight Ensemble (LGB+XGB+CB)', 'LogLoss (60%)': round(loss_eq, 5), 'ROC-AUC (40%)': round(auc_eq, 5), 'Mean Prob': round(oof_eq.mean(), 4)})\n",
            "\n",
            "# Calibrated Optimal Ensemble (68% LGB, 1% XGB, 31% CB)\n",
            "w_lgb, w_xgb, w_cb = 0.680, 0.010, 0.310\n",
            "oof_opt = w_lgb * oof_lgb + w_xgb * oof_xgb + w_cb * oof_cb\n",
            "loss_opt, auc_opt = evaluate_metrics(y, oof_opt)\n",
            "results.append({'Model': 'Calibrated Optimal Ensemble', 'LogLoss (60%)': round(loss_opt, 5), 'ROC-AUC (40%)': round(auc_opt, 5), 'Mean Prob': round(oof_opt.mean(), 4)})\n",
            "\n",
            "df_res = pd.DataFrame(results)\n",
            "display(df_res)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 5. Visualizing Model Performance & Probability Distribution"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
            "\n",
            "# Left: LogLoss vs ROC-AUC comparison\n",
            "sns.barplot(data=df_res, x='Model', y='ROC-AUC (40%)', ax=axes[0], palette='Blues_d')\n",
            "axes[0].set_ylim(0.70, 0.92)\n",
            "axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=35, ha='right')\n",
            "axes[0].set_title('5-Fold Cross-Validation ROC-AUC')\n",
            "\n",
            "# Right: Predicted Probability Distribution vs True Classes\n",
            "sns.histplot(oof_opt[y == 0], bins=50, label='Actual: Non-Stressed (0)', stat='density', alpha=0.5, ax=axes[1], color='blue')\n",
            "sns.histplot(oof_opt[y == 1], bins=50, label='Actual: Stressed (1)', stat='density', alpha=0.5, ax=axes[1], color='red')\n",
            "axes[1].set_title('Predicted Probability Distribution (Optimal Ensemble)')\n",
            "axes[1].set_xlabel('Predicted Probability of Stress')\n",
            "axes[1].legend()\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 6. Submission Verification\n",
            "We inspect the primary submission file to verify format, row count, and bounds."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "sub = pd.read_csv('../submissions/sub_ensemble_weighted.csv')\n",
            "print('Submission Shape:', sub.shape)\n",
            "print('Null values     :', sub.isnull().sum().to_dict())\n",
            "print(f'Prob Range      : [{sub[\"Target\"].min():.5f}, {sub[\"Target\"].max():.5f}]')\n",
            "print(f'Mean Prediction : {sub[\"Target\"].mean():.5f}')\n",
            "sub.head(10)"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open("notebooks/Final_Solution_Walkthrough.ipynb", "w") as f:
    json.dump(notebook, f, indent=2)

print("Final_Solution_Walkthrough.ipynb created successfully!")
