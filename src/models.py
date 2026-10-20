import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
import xgboost as xgb
from src.utils import evaluate_metrics


def train_xgb_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, 
                 cat_cols: list, n_splits: int = 5, seed: int = 42):
    print("\n========== Training XGBoost (Hist, Stratified 5-Fold) ==========", flush=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_losses = []
    fold_aucs = []
    
    # Ensure categorical columns have category dtype
    X_xgb = X.copy()
    X_test_xgb = X_test.copy()
    for col in cat_cols:
        X_xgb[col] = X_xgb[col].astype('category')
        X_test_xgb[col] = pd.Categorical(X_test_xgb[col], categories=X_xgb[col].cat.categories)
        
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'tree_method': 'hist',
        'device': 'cpu',
        'n_jobs': 2,
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'enable_categorical': True,
        'random_state': seed,
        'n_estimators': 450,
        'early_stopping_rounds': 50
    }
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_xgb, y)):
        X_tr, y_tr = X_xgb.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X_xgb.iloc[val_idx], y.iloc[val_idx]
        
        model = xgb.XGBClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False
        )
        
        val_pred = model.predict_proba(X_va)[:, 1]
        oof_preds[val_idx] = val_pred
        loss, auc = evaluate_metrics(y_va, val_pred)
        fold_losses.append(loss)
        fold_aucs.append(auc)
        print(f"XGB Fold {fold+1} -> LogLoss: {loss:.5f} | ROC-AUC: {auc:.5f} (Best Iter: {getattr(model, 'best_iteration', 'N/A')})", flush=True)
        
        test_preds += model.predict_proba(X_test_xgb)[:, 1] / n_splits
        
    overall_loss, overall_auc = evaluate_metrics(y, oof_preds)
    print(f"==> XGBoost Overall OOF -> LogLoss: {overall_loss:.5f} | ROC-AUC: {overall_auc:.5f}", flush=True)
    return oof_preds, test_preds, overall_loss, overall_auc


def train_lgb_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, 
                 cat_cols: list, n_splits: int = 5, seed: int = 42):
    print("\n========== Training LightGBM (Stratified 5-Fold) ==========", flush=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_losses = []
    fold_aucs = []
    
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': -1,
        'max_bin': 127,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'min_child_samples': 30,
        'n_estimators': 450,
        'random_state': seed,
        'verbose': -1,
        'n_jobs': 2
    }
    
    feature_importances = pd.DataFrame(index=X.columns)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
        
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)]
        )
        
        val_pred = model.predict_proba(X_va)[:, 1]
        oof_preds[val_idx] = val_pred
        loss, auc = evaluate_metrics(y_va, val_pred)
        fold_losses.append(loss)
        fold_aucs.append(auc)
        print(f"LGB Fold {fold+1} -> LogLoss: {loss:.5f} | ROC-AUC: {auc:.5f} (Best Iter: {model.best_iteration_})", flush=True)
        
        test_preds += model.predict_proba(X_test)[:, 1] / n_splits
        feature_importances[f'fold_{fold+1}'] = model.feature_importances_
        
    overall_loss, overall_auc = evaluate_metrics(y, oof_preds)
    print(f"==> LightGBM Overall OOF -> LogLoss: {overall_loss:.5f} | ROC-AUC: {overall_auc:.5f}", flush=True)
    
    feature_importances['mean_importance'] = feature_importances.mean(axis=1)
    return oof_preds, test_preds, overall_loss, overall_auc, feature_importances


def train_catboost_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, 
                      cat_cols: list, n_splits: int = 5, seed: int = 42):
    print("\n========== Training CatBoost (Stratified 5-Fold) ==========", flush=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_losses = []
    fold_aucs = []
    
    X_cb = X.copy()
    X_test_cb = X_test.copy()
    for col in cat_cols:
        X_cb[col] = X_cb[col].astype(str)
        X_test_cb[col] = X_test_cb[col].astype(str)
        
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_cb, y)):
        X_tr, y_tr = X_cb.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X_cb.iloc[val_idx], y.iloc[val_idx]
        
        model = CatBoostClassifier(
            iterations=400,
            learning_rate=0.06,
            depth=6,
            loss_function='Logloss',
            eval_metric='Logloss',
            random_seed=seed + fold,
            early_stopping_rounds=60,
            verbose=False,
            thread_count=2
        )
        
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cat_cols, use_best_model=True)
        
        val_pred = model.predict_proba(X_va)[:, 1]
        oof_preds[val_idx] = val_pred
        loss, auc = evaluate_metrics(y_va, val_pred)
        fold_losses.append(loss)
        fold_aucs.append(auc)
        print(f"CatBoost Fold {fold+1} -> LogLoss: {loss:.5f} | ROC-AUC: {auc:.5f} (Best Iter: {model.get_best_iteration()})", flush=True)
        
        test_preds += model.predict_proba(X_test_cb)[:, 1] / n_splits
        
    overall_loss, overall_auc = evaluate_metrics(y, oof_preds)
    print(f"==> CatBoost Overall OOF -> LogLoss: {overall_loss:.5f} | ROC-AUC: {overall_auc:.5f}", flush=True)
    return oof_preds, test_preds, overall_loss, overall_auc
