"""
Fast ICU Length of Stay Prediction with Optimized Ensemble
Reduced CV folds and optimized for quick results
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
import lightgbm as lgb
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

np.random.seed(42)

print("="*70)
print("ICU LENGTH OF STAY PREDICTION - FAST ENSEMBLE")
print("="*70)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("\n[1/6] Loading data...")
df_train = pd.read_csv('mimic_train.csv')
df_test = pd.read_csv('Xtest.csv')
df_diagnoses = pd.read_csv('MIMIC_diagnoses.csv')

print(f"  Training: {df_train.shape[0]:,} samples x {df_train.shape[1]} features")
print(f"  Test: {df_test.shape[0]:,} samples x {df_test.shape[1]} features")

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

print("\n[2/6] Feature engineering...")

# Remove leak columns
LEAK_COLS = ['HOSPITAL_EXPIRE_FLAG', 'DEATHTIME', 'DOD', 'DISCHTIME', 'Diff']
df_train_fe = df_train.drop(columns=[c for c in LEAK_COLS if c in df_train.columns])
df_test_fe = df_test.drop(columns=[c for c in LEAK_COLS if c in df_test.columns])

# Build diagnosis features
diag = df_diagnoses.copy()
diag.columns = diag.columns.str.lower()
diag['icd9_code'] = diag['icd9_code'].astype(str).str.replace('.', '', regex=False)
diag['icd9_prefix'] = diag['icd9_code'].str[:3]

agg = diag.groupby('hadm_id').agg(
    diag_count=('icd9_code', 'size'),
    diag_unique=('icd9_code', 'nunique')
).reset_index()

# Merge diagnosis features
df_train_fe = df_train_fe.merge(agg, on='hadm_id', how='left')
df_test_fe = df_test_fe.merge(agg, on='hadm_id', how='left')

# Fill missing values
df_train_fe = df_train_fe.fillna(df_train_fe.median(numeric_only=True))
df_test_fe = df_test_fe.fillna(df_test_fe.median(numeric_only=True))

# Select numeric features only
feature_cols = [c for c in df_train_fe.columns 
                if c not in ['LOS', 'subject_id', 'hadm_id', 'icustay_id', 'row_id', 'Unnamed: 0'] 
                and df_train_fe[c].dtype in [np.float64, np.int64]]

X_train = df_train_fe[feature_cols].values.astype(np.float32)
X_test = df_test_fe[feature_cols].values.astype(np.float32)

print(f"  {len(feature_cols)} numeric features selected")

# ============================================================================
# 3. TARGET PROCESSING
# ============================================================================

print("\n[3/6] Target processing...")

MAX_LOS = 12.0
y_raw = np.clip(df_train_fe['LOS'].values, 0, MAX_LOS)
y_log = np.log1p(y_raw)
groups = df_train_fe['subject_id'].values

print(f"  LOS mean: {y_raw.mean():.2f} days (clipped @ {MAX_LOS})")

# Scaling for distance-based methods
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================================
# 4. DEFINE MODELS
# ============================================================================

print("\n[4/6] Training models (5-fold GroupKFold CV)...")

models = {
    'lgbm': LGBMRegressor(n_estimators=1000, learning_rate=0.05, num_leaves=64, 
                         random_state=42, n_jobs=-1, verbose=-1),
    'xgb': XGBRegressor(n_estimators=800, learning_rate=0.05, max_depth=6, 
                       random_state=42, n_jobs=-1),
    'rf': RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1),
    'gbm': GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, 
                                     max_depth=5, random_state=42),
    'svr': SVR(kernel='rbf', C=50, gamma=0.001),
    'knn': KNeighborsRegressor(n_neighbors=10, weights='distance', n_jobs=-1)
}

# ============================================================================
# 5. CROSS-VALIDATION
# ============================================================================

gkf = GroupKFold(n_splits=5)
cv_results = {}
oof_predictions = {}

for model_name, model in models.items():
    print(f"\n  {model_name.upper()}:")
    
    fold_scores = []
    oof = np.zeros(len(y_raw))
    
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X_train, y_raw, groups)):
        # Select data
        if model_name in ['svr', 'knn']:
            X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
        else:
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
        
        y_tr = y_log[train_idx]
        y_val = y_raw[val_idx]
        
        # Train
        m = model.__class__(**model.get_params())
        m.fit(X_tr, y_tr)
        
        # Predict
        pred = np.clip(np.expm1(m.predict(X_val)), 0, MAX_LOS)
        oof[val_idx] = pred
        
        rmse = np.sqrt(mean_squared_error(y_val, pred))
        fold_scores.append(rmse)
        print(f"    Fold {fold_idx+1}: RMSE = {rmse:.4f}")
    
    avg_rmse = np.mean(fold_scores)
    cv_results[model_name] = avg_rmse
    oof_predictions[model_name] = oof
    print(f"    Average: RMSE = {avg_rmse:.4f}")

# ============================================================================
# 6. ENSEMBLE & PREDICTIONS
# ============================================================================

print("\n[5/6] Stacking ensemble...")

# Train meta-learner
stack_train = np.column_stack([oof_predictions[name] for name in sorted(models.keys())])
meta = ElasticNet(alpha=0.0001, l1_ratio=0.15, max_iter=5000)
meta.fit(stack_train, y_raw)

ensemble_oof = np.clip(meta.predict(stack_train), 0, MAX_LOS)
ensemble_rmse = np.sqrt(mean_squared_error(y_raw, ensemble_oof))

# Final predictions
print("\n[6/6] Final predictions...")

final_models = {}
test_preds = {}

for model_name, model in models.items():
    if model_name in ['svr', 'knn']:
        X, X_t = X_train_scaled, X_test_scaled
    else:
        X, X_t = X_train, X_test
    
    m = model.__class__(**model.get_params())
    m.fit(X, y_log)
    final_models[model_name] = m
    test_preds[model_name] = np.clip(np.expm1(m.predict(X_t)), 0, MAX_LOS)

stack_test = np.column_stack([test_preds[name] for name in sorted(models.keys())])
ensemble_test = np.clip(meta.predict(stack_test), 0, MAX_LOS)

# ============================================================================
# 7. RESULTS
# ============================================================================

print("\n" + "="*70)
print("RESULTS")
print("="*70)

print("\n[CV Performance]")
for name in sorted(cv_results.keys()):
    print(f"  {name:5s}: {cv_results[name]:.4f}")

print(f"\n[Ensemble]")
best_single = min(cv_results.values())
print(f"  Best single: {best_single:.4f}")
print(f"  Ensemble:    {ensemble_rmse:.4f}")
print(f"  Improvement: {(best_single - ensemble_rmse) / best_single * 100:+.2f}%")

# Create submission
submission = pd.DataFrame({
    'icustay_id': df_test['icustay_id'].values,
    'LOS': ensemble_test
})

submission.to_csv('submission_advanced_ensemble.csv', index=False)

print(f"\n[Output]")
print(f"  Predictions: Mean={ensemble_test.mean():.2f}, Std={ensemble_test.std():.2f}")
print(f"  File: submission_advanced_ensemble.csv")
print(f"  Shape: {submission.shape}")

print("\n" + "="*70)
print("SUCCESS - ICU LOS Prediction Complete!")
print("="*70)

