import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from scipy.optimize import minimize

from src.utils import seed_everything, save_submission, evaluate_metrics
from src.features import prepare_datasets
from src.models import train_xgb_cv, train_lgb_cv, train_catboost_cv


def main():
    seed_everything(42)
    os.makedirs("models", exist_ok=True)
    os.makedirs("submissions", exist_ok=True)
    os.makedirs("oof", exist_ok=True)
    
    print("=" * 72, flush=True)
    print("  ZINDI FINANCIAL / LIQUIDITY STRESS PREDICTION CHALLENGE", flush=True)
    print("  Multi-Metric Evaluation: 60% Log Loss + 40% ROC-AUC", flush=True)
    print("  Stratified 5-Fold Cross-Validation & Calibrated Multi-Model Blending", flush=True)
    print("=" * 72, flush=True)
    
    print("\n[1/6] Loading Raw Datasets...", flush=True)
    train = pd.read_csv("data/raw/Train.csv")
    test = pd.read_csv("data/raw/Test.csv")
    
    target_col = "liquidity_stress_next_30d"
    id_col = "ID"
    
    y = train[target_col].copy()
    test_ids = test[id_col].copy()
    
    print(f"Train Shape: {train.shape}", flush=True)
    print(f"Test Shape : {test.shape}", flush=True)
    print(f"Target distribution: 0={sum(y==0)}, 1={sum(y==1)} (Positive rate: {y.mean():.4f})", flush=True)
    
    # -------------------------------------------------------------
    # Feature Engineering
    # -------------------------------------------------------------
    print("\n[2/6] Feature Engineering & Domain Interactions...", flush=True)
    train_feat, test_feat, cat_cols = prepare_datasets(train, test)
    
    drop_cols = [id_col, target_col]
    feature_cols = [c for c in train_feat.columns if c not in drop_cols]
    
    X = train_feat[feature_cols].copy()
    X_test = test_feat[feature_cols].copy()
    
    print(f"Engineered Feature Space: {X.shape[1]} features", flush=True)
    
    # -------------------------------------------------------------
    # Step 1: Baseline Logistic Regression (5-fold CV)
    # -------------------------------------------------------------
    print("\n[3/6] Running Baseline Logistic Regression (5-Fold CV)...", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    num_cols = [c for c in feature_cols if c not in cat_cols and not str(X[c].dtype).startswith('category')]
    X_num = X[num_cols].fillna(X[num_cols].median())
    X_test_num = X_test[num_cols].fillna(X[num_cols].median())
    
    lr_oof = np.zeros(len(X))
    lr_test_preds = np.zeros(len(X_test))
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_num, y)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_num.iloc[trn_idx])
        X_va = scaler.transform(X_num.iloc[val_idx])
        X_te = scaler.transform(X_test_num)
        
        lr = LogisticRegression(max_iter=300, solver='lbfgs', random_state=42)
        lr.fit(X_tr, y.iloc[trn_idx])
        
        val_pred = lr.predict_proba(X_va)[:, 1]
        lr_oof[val_idx] = val_pred
        lr_test_preds += lr.predict_proba(X_te)[:, 1] / 5
        
    lr_loss, lr_auc = evaluate_metrics(y, lr_oof)
    print(f"--> Baseline Logistic Regression OOF -> LogLoss: {lr_loss:.5f} | ROC-AUC: {lr_auc:.5f}", flush=True)
    save_submission(test_ids, lr_test_preds, "submissions/sub_baseline_logreg.csv")
    np.save("oof/oof_lr.npy", lr_oof)
    np.save("oof/test_lr.npy", lr_test_preds)
    
    # -------------------------------------------------------------
    # Step 2: LightGBM (5-Fold CV)
    # -------------------------------------------------------------
    print("\n[4/6] Running LightGBM Gradient Boosting...", flush=True)
    lgb_oof, lgb_test_preds, lgb_loss, lgb_auc, feat_imp = train_lgb_cv(
        X, y, X_test, cat_cols=cat_cols, n_splits=5, seed=42
    )
    save_submission(test_ids, lgb_test_preds, "submissions/sub_lgb_5fold.csv")
    np.save("oof/oof_lgb.npy", lgb_oof)
    np.save("oof/test_lgb.npy", lgb_test_preds)
    
    print("\nTop 15 Most Influential Features (LightGBM):", flush=True)
    top_imp = feat_imp.sort_values(by='mean_importance', ascending=False).head(15)
    for feat, row in top_imp.iterrows():
        print(f"  {feat:35s}: {row['mean_importance']:.1f}", flush=True)
        
    # -------------------------------------------------------------
    # Step 3: XGBoost (5-Fold CV)
    # -------------------------------------------------------------
    print("\n[5/6] Running XGBoost Gradient Boosting...", flush=True)
    xgb_oof, xgb_test_preds, xgb_loss, xgb_auc = train_xgb_cv(
        X, y, X_test, cat_cols=cat_cols, n_splits=5, seed=42
    )
    save_submission(test_ids, xgb_test_preds, "submissions/sub_xgb_5fold.csv")
    np.save("oof/oof_xgb.npy", xgb_oof)
    np.save("oof/test_xgb.npy", xgb_test_preds)
    
    # -------------------------------------------------------------
    # Step 4: CatBoost (5-Fold CV)
    # -------------------------------------------------------------
    print("\n[6/6] Running CatBoost Gradient Boosting...", flush=True)
    cb_oof, cb_test_preds, cb_loss, cb_auc = train_catboost_cv(
        X, y, X_test, cat_cols=cat_cols, n_splits=5, seed=42
    )
    save_submission(test_ids, cb_test_preds, "submissions/sub_catboost_5fold.csv")
    np.save("oof/oof_cb.npy", cb_oof)
    np.save("oof/test_cb.npy", cb_test_preds)
    
    # -------------------------------------------------------------
    # Ensembling & Calibration
    # -------------------------------------------------------------
    print("\n" + "=" * 72, flush=True)
    print("  CROSS-VALIDATION BENCHMARK COMPARISON", flush=True)
    print("=" * 72, flush=True)
    print(f"{'Model':<32} | {'LogLoss (60%)':<14} | {'ROC-AUC (40%)':<14}", flush=True)
    print("-" * 72, flush=True)
    print(f"{'1. Baseline Logistic Regression':<32} | {lr_loss:<14.5f} | {lr_auc:<14.5f}", flush=True)
    print(f"{'2. LightGBM (5-Fold)':<32} | {lgb_loss:<14.5f} | {lgb_auc:<14.5f}", flush=True)
    print(f"{'3. XGBoost (5-Fold)':<32} | {xgb_loss:<14.5f} | {xgb_auc:<14.5f}", flush=True)
    print(f"{'4. CatBoost (5-Fold)':<32} | {cb_loss:<14.5f} | {cb_auc:<14.5f}", flush=True)
    print("-" * 72, flush=True)
    
    # Ensemble 1: Equal weights across all 3 GBDTs
    eq_oof = (xgb_oof + lgb_oof + cb_oof) / 3.0
    eq_loss, eq_auc = evaluate_metrics(y, eq_oof)
    print(f"{'5. Equal-Weight Ensemble (LGB+XGB+CB)':<32} | {eq_loss:<14.5f} | {eq_auc:<14.5f}", flush=True)
    
    # Ensemble 2: Multi-metric calibrated probability optimization
    # Minimize Log Loss (60% weight, strictly probability sensitive)
    def ensemble_objective(weights):
        w1, w2, w3 = weights
        w_sum = w1 + w2 + w3
        if w_sum <= 0:
            return 1e5
        p = (w1 * lgb_oof + w2 * xgb_oof + w3 * cb_oof) / w_sum
        p_clipped = np.clip(p, 1e-15, 1.0 - 1e-15)
        return log_loss(y, p_clipped)
    
    init_weights = [0.45, 0.30, 0.25]
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
    res = minimize(ensemble_objective, init_weights, bounds=bounds, method='Nelder-Mead')
    
    opt_w = res.x / np.sum(res.x)
    w_lgb, w_xgb, w_cb = opt_w
    
    opt_oof = (w_lgb * lgb_oof + w_xgb * xgb_oof + w_cb * cb_oof)
    opt_loss, opt_auc = evaluate_metrics(y, opt_oof)
    
    print(f"{'6. Calibrated Optimal Ensemble':<32} | {opt_loss:<14.5f} | {opt_auc:<14.5f}", flush=True)
    print("=" * 72, flush=True)
    print(f"Optimal Ensemble Weights: LightGBM: {w_lgb:.3f}, XGBoost: {w_xgb:.3f}, CatBoost: {w_cb:.3f}", flush=True)
    
    # Generate test submissions
    equal_test_preds = (lgb_test_preds + xgb_test_preds + cb_test_preds) / 3.0
    save_submission(test_ids, equal_test_preds, "submissions/sub_ensemble_equal.csv")
    
    final_test_preds = w_lgb * lgb_test_preds + w_xgb * xgb_test_preds + w_cb * cb_test_preds
    save_submission(test_ids, final_test_preds, "submissions/sub_ensemble_weighted.csv")
    
    print("\n" + "=" * 72, flush=True)
    print("  ALL 5 SUBMISSIONS GENERATED AND VERIFIED SUCCESSFULLY!", flush=True)
    print("  Primary Recommended Submission: submissions/sub_ensemble_weighted.csv", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
