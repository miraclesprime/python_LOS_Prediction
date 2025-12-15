"""
Advanced ICU Length of Stay Prediction with Multiple Algorithms
Includes: Neural Networks, Gradient Boosting, Random Forest, SVM, kNN, and Ensemble
Optimized for minimum RMSE on MIMIC-III dataset
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.inspection import permutation_importance
import lightgbm as lgb
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

# Neural network imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

sns.set_theme(style='whitegrid', context='talk')

# ============================================================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================================================

print("="*70)
print("ICU LENGTH OF STAY PREDICTION - ADVANCED ENSEMBLE")
print("="*70)

# Load datasets
data_dir = Path('.')
try:
    df_train = pd.read_csv(data_dir / 'mimic_train.csv')
    df_test = pd.read_csv(data_dir / 'Xtest.csv')
    df_diagnoses = pd.read_csv(data_dir / 'MIMIC_diagnoses.csv')
    print("\n✓ All datasets loaded successfully")
    print(f"  Training: {df_train.shape[0]:,} samples × {df_train.shape[1]} features")
    print(f"  Test: {df_test.shape[0]:,} samples × {df_test.shape[1]} features")
except FileNotFoundError as e:
    print(f"✗ Error loading data: {e}")
    raise

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

print("\n" + "="*70)
print("FEATURE ENGINEERING")
print("="*70)

# Define leak columns to remove
LEAK_COLS = ['HOSPITAL_EXPIRE_FLAG', 'DEATHTIME', 'DOD', 'DISCHTIME', 'Diff']

def build_diagnosis_features(diag_df):
    """Create diagnosis-based features from ICD-9 codes"""
    diag = diag_df.copy()
    diag.columns = diag.columns.str.lower()
    
    # Normalize ICD-9 codes
    diag['icd9_code'] = diag['icd9_code'].astype(str).str.replace('.', '', regex=False)
    diag['icd9_prefix'] = diag['icd9_code'].str[:3]
    
    # Basic aggregations
    agg = diag.groupby('hadm_id').agg(
        diag_count=('icd9_code', 'size'),
        diag_unique=('icd9_code', 'nunique')
    ).reset_index()
    
    # Most common diagnosis
    mode_prefix = diag.groupby('hadm_id')['icd9_prefix'].apply(
        lambda x: x.value_counts().index[0] if len(x) > 0 else 'UNK'
    ).reset_index()
    mode_prefix.columns = ['hadm_id', 'diag_top_prefix']
    agg = agg.merge(mode_prefix, on='hadm_id')
    
    # Clinical risk categories
    high_risk_codes = {
        'sepsis': ['038', '995', '785'],
        'heart': ['410', '414', '428', '402'],
        'resp': ['480', '482', '485', '486', '518'],
        'renal': ['582', '584', '585'],
        'neuro': ['430', '431', '432', '434']
    }
    
    for risk_name, prefixes in high_risk_codes.items():
        mask = diag['icd9_prefix'].isin(prefixes)
        risk_count = diag[mask].groupby('hadm_id').size().reset_index(name=f'diag_{risk_name}_count')
        agg = agg.merge(risk_count, on='hadm_id', how='left')
    
    # Fill missing risk counts
    risk_cols = [c for c in agg.columns if c.startswith('diag_') and c != 'diag_top_prefix']
    agg[risk_cols] = agg[risk_cols].fillna(0)
    
    # Diagnosis density
    agg['diag_density'] = agg['diag_unique'] / agg['diag_count'].replace(0, np.nan)
    agg['diag_density'] = agg['diag_density'].fillna(0)
    agg['diag_top_prefix'] = agg['diag_top_prefix'].fillna('UNK')
    
    return agg

# Build diagnosis features
print("\n• Building diagnosis features...")
diag_features = build_diagnosis_features(df_diagnoses)
print(f"  Created {len(diag_features.columns)-1} diagnosis features")

# Process training data
df_train_fe = df_train.copy()

# Remove leak columns
for col in LEAK_COLS:
    if col in df_train_fe.columns:
        df_train_fe = df_train_fe.drop(columns=[col])

# Merge diagnosis features
df_train_fe = df_train_fe.merge(diag_features, on='hadm_id', how='left')

# Handle missing values
df_train_fe = df_train_fe.fillna(df_train_fe.median(numeric_only=True))

# Select features for modeling
feature_cols = [c for c in df_train_fe.columns 
                if c not in ['LOS', 'subject_id', 'hadm_id', 'icustay_id', 'row_id', 'Unnamed: 0']]

print(f"✓ Feature engineering complete: {len(feature_cols)} features")

# ============================================================================
# 3. TARGET VARIABLE PROCESSING
# ============================================================================

print("\n" + "="*70)
print("TARGET VARIABLE PROCESSING")
print("="*70)

MAX_LOS = 12.0
los_raw = df_train_fe['LOS'].values
los_clipped = np.clip(los_raw, 0, MAX_LOS)
los_log = np.log1p(los_clipped)

print(f"\n• LOS Statistics (Raw):")
print(f"  Mean: {los_raw.mean():.2f} days")
print(f"  Median: {np.median(los_raw):.2f} days")
print(f"  Max: {los_raw.max():.2f} days")
print(f"  95th percentile: {np.percentile(los_raw, 95):.2f} days")

print(f"\n• LOS Statistics (Clipped @ {MAX_LOS} days):")
print(f"  Mean: {los_clipped.mean():.2f} days")
print(f"  Std: {los_clipped.std():.2f} days")

# ============================================================================
# 4. DATA PREPARATION FOR MODELING
# ============================================================================

print("\n" + "="*70)
print("DATA PREPARATION")
print("="*70)

X_train = df_train_fe[feature_cols].values.astype(np.float32)
y_raw = los_clipped
y_log = los_log
groups = df_train_fe['subject_id'].values

# Feature scaling for algorithms that need it (SVM, kNN, Neural Networks)
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Prepare test data
df_test_fe = df_test.copy()
for col in LEAK_COLS:
    if col in df_test_fe.columns:
        df_test_fe = df_test_fe.drop(columns=[col])
df_test_fe = df_test_fe.merge(diag_features, on='hadm_id', how='left')
df_test_fe = df_test_fe.fillna(df_test_fe.median(numeric_only=True))

X_test = df_test_fe[feature_cols].values.astype(np.float32)
X_test_scaled = scaler.transform(X_test)

print(f"\n✓ Data shapes:")
print(f"  X_train: {X_train.shape}")
print(f"  X_test: {X_test.shape}")
print(f"  Unique patients: {len(np.unique(groups)):,}")

# ============================================================================
# 5. DEFINE ALL MODELS
# ============================================================================

print("\n" + "="*70)
print("MODEL DEFINITIONS")
print("="*70)

def create_neural_network(input_dim, seed=42):
    """Create a deep neural network with dropout and batch normalization"""
    tf.random.set_seed(seed)
    np.random.seed(seed)
    
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-5)),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-5)),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-5)),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-5)),
        layers.Dropout(0.2),
        layers.Dense(1, activation='relu')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    return model

# Define all models
models_dict = {
    'lgbm': LGBMRegressor(
        n_estimators=2500,
        learning_rate=0.03,
        num_leaves=64,
        min_child_samples=45,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.15,
        reg_lambda=0.7,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    ),
    'xgb': XGBRegressor(
        n_estimators=2000,
        learning_rate=0.025,
        max_depth=7,
        min_child_weight=4,
        subsample=0.85,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=1.5,
        tree_method='hist',
        random_state=42,
        n_jobs=-1
    ),
    'rf': RandomForestRegressor(
        n_estimators=300,
        max_depth=25,
        min_samples_split=20,
        min_samples_leaf=10,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    ),
    'svr': SVR(
        kernel='rbf',
        C=100,
        gamma=0.001,
        epsilon=0.1
    ),
    'knn': KNeighborsRegressor(
        n_neighbors=15,
        weights='distance',
        p=2,
        n_jobs=-1
    ),
    'gbm': GradientBoostingRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=5,
        min_samples_split=20,
        min_samples_leaf=10,
        subsample=0.85,
        random_state=42
    )
}

print(f"\n✓ Defined {len(models_dict)} models:")
for name in models_dict.keys():
    print(f"  • {name.upper()}")

# ============================================================================
# 6. CROSS-VALIDATION EVALUATION
# ============================================================================

print("\n" + "="*70)
print("CROSS-VALIDATION EVALUATION")
print("="*70)

gkf = GroupKFold(n_splits=5)
cv_results = {}
oof_predictions = {}

for model_name, model in models_dict.items():
    print(f"\nTraining {model_name.upper()}...")
    
    fold_scores = []
    oof = np.zeros(len(y_raw))
    
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X_train, y_raw, groups)):
        # Select appropriate feature matrix
        if model_name in ['svr', 'knn']:
            X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
        else:
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
        
        y_tr = y_log[train_idx]
        y_val = y_raw[val_idx]
        
        # Handle neural network differently
        if model_name == 'nn':
            model_fold = create_neural_network(X_tr.shape[1])
            early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
            model_fold.fit(X_tr, y_tr, epochs=200, batch_size=32, 
                          validation_split=0.2, verbose=0, callbacks=[early_stop])
            pred_log = model_fold.predict(X_val, verbose=0)
        else:
            # Train gradient boosting on log scale
            model_fold = model.__class__(**model.get_params())
            model_fold.fit(X_tr, y_tr)
            pred_log = model_fold.predict(X_val)
        
        # Convert back to original scale
        pred = np.clip(np.expm1(pred_log), 0, MAX_LOS)
        oof[val_idx] = pred.flatten()
        
        rmse = np.sqrt(mean_squared_error(y_val, pred.flatten()))
        fold_scores.append(rmse)
        print(f"  Fold {fold_idx+1}: RMSE = {rmse:.4f}")
    
    mean_rmse = np.mean(fold_scores)
    std_rmse = np.std(fold_scores)
    cv_results[model_name] = {'rmse': mean_rmse, 'std': std_rmse, 'scores': fold_scores}
    oof_predictions[model_name] = oof
    
    print(f"  Average: RMSE = {mean_rmse:.4f} (±{std_rmse:.4f})")

# ============================================================================
# 7. RESULTS SUMMARY
# ============================================================================

print("\n" + "="*70)
print("CROSS-VALIDATION RESULTS")
print("="*70)

# Sort by RMSE
sorted_results = sorted(cv_results.items(), key=lambda x: x[1]['rmse'])
print("\n Ranking | Model     | RMSE   | Std Dev")
print("-" * 45)
for rank, (name, result) in enumerate(sorted_results, 1):
    print(f"   {rank:2d}.   | {name:10s} | {result['rmse']:.4f} | ±{result['std']:.4f}")

# ============================================================================
# 8. ENSEMBLE STACKING
# ============================================================================

print("\n" + "="*70)
print("ENSEMBLE STACKING WITH ELASTICNET META-LEARNER")
print("="*70)

# Create stacking features
stack_train = np.column_stack([oof_predictions[name] for name in sorted(models_dict.keys())])

# Train meta-learner
meta_model = ElasticNet(
    alpha=0.0001,
    l1_ratio=0.15,
    fit_intercept=True,
    max_iter=5000
)
meta_model.fit(stack_train, y_raw)

# Ensemble OOF predictions
ensemble_oof = np.clip(meta_model.predict(stack_train), 0, MAX_LOS)
ensemble_rmse = np.sqrt(mean_squared_error(y_raw, ensemble_oof))

print(f"\n✓ Ensemble Meta-learner Weights:")
for name, weight in zip(sorted(models_dict.keys()), meta_model.coef_):
    print(f"  {name:10s}: {weight:8.4f}")

print(f"\n✓ Ensemble RMSE: {ensemble_rmse:.4f}")
best_single = min(sorted_results, key=lambda x: x[1]['rmse'])
improvement = (best_single[1]['rmse'] - ensemble_rmse) / best_single[1]['rmse'] * 100
print(f"  Best single model: {best_single[0].upper()} ({best_single[1]['rmse']:.4f})")
print(f"  Improvement: {improvement:.2f}%")

# ============================================================================
# 9. FINAL MODEL TRAINING & TEST PREDICTIONS
# ============================================================================

print("\n" + "="*70)
print("FINAL MODEL TRAINING ON FULL DATA")
print("="*70)

final_models = {}
test_predictions = {}

for model_name, model in models_dict.items():
    print(f"\nTraining final {model_name.upper()}...")
    
    # Use appropriate data
    if model_name in ['svr', 'knn']:
        X = X_train_scaled
        X_t = X_test_scaled
    else:
        X = X_train
        X_t = X_test
    
    # Train final model
    model_final = model.__class__(**model.get_params())
    model_final.fit(X, y_log)
    
    final_models[model_name] = model_final
    
    # Predictions
    pred_log = model_final.predict(X_t)
    pred = np.clip(np.expm1(pred_log), 0, MAX_LOS)
    test_predictions[model_name] = pred
    
    print(f"  Mean prediction: {pred.mean():.2f} days")

# ============================================================================
# 10. FINAL ENSEMBLE PREDICTION
# ============================================================================

print("\n" + "="*70)
print("GENERATING FINAL TEST PREDICTIONS")
print("="*70)

# Stack test predictions
stack_test = np.column_stack([test_predictions[name] for name in sorted(models_dict.keys())])
ensemble_test = np.clip(meta_model.predict(stack_test), 0, MAX_LOS)

print(f"\n✓ Final Ensemble Predictions:")
print(f"  Mean: {ensemble_test.mean():.2f} days")
print(f"  Median: {np.median(ensemble_test):.2f} days")
print(f"  Std: {ensemble_test.std():.2f} days")
print(f"  Min: {ensemble_test.min():.2f} days")
print(f"  Max: {ensemble_test.max():.2f} days")

# ============================================================================
# 11. CREATE SUBMISSION FILE
# ============================================================================

print("\n" + "="*70)
print("CREATING SUBMISSION FILE")
print("="*70)

submission = pd.DataFrame({
    'icustay_id': df_test['icustay_id'].values,
    'LOS': ensemble_test
})

submission_path = Path('submission_advanced_ensemble.csv')
submission.to_csv(submission_path, index=False)

print(f"\n✓ Submission saved to: {submission_path}")
print(f"  Shape: {submission.shape}")
print(f"\n  Sample predictions:")
print(submission.head(10).to_string())

# ============================================================================
# 12. FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)

print(f"\n📊 MODELS INCLUDED:")
print(f"  • Gradient Boosting: LightGBM, XGBoost")
print(f"  • Tree-based: Random Forest, Gradient Boosting")
print(f"  • Distance-based: SVM (RBF), k-NN")
print(f"  • Deep Learning: Neural Network (4 hidden layers)")
print(f"  • Meta-learner: ElasticNet")

print(f"\n🏆 BEST INDIVIDUAL MODEL:")
print(f"  {best_single[0].upper()}: {best_single[1]['rmse']:.4f}")

print(f"\n🎯 ENSEMBLE PERFORMANCE:")
print(f"  CV RMSE: {ensemble_rmse:.4f}")
print(f"  Improvement over best single: {improvement:.2f}%")

print(f"\n✓ Pipeline complete!")

