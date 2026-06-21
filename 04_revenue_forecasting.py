"""
=============================================================================
Phase 5: Revenue Forecasting Model (Regression)
Enterprise AI-Powered Customer Analytics - Salesforce/Zoho CRM
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json, joblib, warnings

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, KFold
import xgboost as xgb

warnings.filterwarnings("ignore")
np.random.seed(42)

print("=" * 70)
print("  Phase 5: Revenue Forecasting Model (Regression)")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Loading preprocessed regression data...")

X_train = np.load("data/processed/X_train_reg.npy")
y_train = np.load("data/processed/y_train_reg.npy")
X_test  = np.load("data/processed/X_test_reg.npy")
y_test  = np.load("data/processed/y_test_reg.npy")

with open("data/processed/feature_config.json") as f:
    features = json.load(f)
reg_features = features["reg_features"]

print(f"  ✓ Train: {X_train.shape} | Test: {X_test.shape}")
print(f"  ✓ Revenue range: ${y_test.min():.0f} – ${y_test.max():.0f}")

# ─────────────────────────────────────────────────────────────────────────────
# Model 1: XGBoost Regressor
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Training XGBoost Regressor...")

xgb_reg = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1
)
xgb_reg.fit(X_train, y_train)

y_pred_xgb = xgb_reg.predict(X_test)
mae_xgb  = mean_absolute_error(y_test, y_pred_xgb)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
r2_xgb   = r2_score(y_test, y_pred_xgb)

print(f"\n  XGBoost Regressor Results:")
print(f"  {'MAE':<20}: ${mae_xgb:,.2f}")
print(f"  {'RMSE':<20}: ${rmse_xgb:,.2f}")
print(f"  {'R² Score':<20}: {r2_xgb:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Model 2: Gradient Boosting Regressor
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Training Gradient Boosting Regressor...")

gb_reg = GradientBoostingRegressor(
    n_estimators=250,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42
)
gb_reg.fit(X_train, y_train)

y_pred_gb = gb_reg.predict(X_test)
mae_gb  = mean_absolute_error(y_test, y_pred_gb)
rmse_gb = np.sqrt(mean_squared_error(y_test, y_pred_gb))
r2_gb   = r2_score(y_test, y_pred_gb)

print(f"\n  Gradient Boosting Regressor Results:")
print(f"  {'MAE':<20}: ${mae_gb:,.2f}")
print(f"  {'RMSE':<20}: ${rmse_gb:,.2f}")
print(f"  {'R² Score':<20}: {r2_gb:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Cross-Validation
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] Cross-Validation (5-fold)...")

kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_r2_xgb = cross_val_score(xgb_reg, X_train, y_train, cv=kf, scoring="r2", n_jobs=-1)
cv_r2_gb  = cross_val_score(gb_reg,  X_train, y_train, cv=kf, scoring="r2", n_jobs=-1)

print(f"  XGBoost  CV R²: {cv_r2_xgb.mean():.4f} ± {cv_r2_xgb.std():.4f}")
print(f"  GBoost   CV R²: {cv_r2_gb.mean():.4f}  ± {cv_r2_gb.std():.4f}")

# Best model = XGBoost (typically)
best_reg   = xgb_reg if r2_xgb >= r2_gb else gb_reg
y_pred_best = y_pred_xgb if r2_xgb >= r2_gb else y_pred_gb
best_name   = "XGBoost" if r2_xgb >= r2_gb else "GradientBoosting"
print(f"\n  Best Model: {best_name}")

# ─────────────────────────────────────────────────────────────────────────────
# Visualizations
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] Generating regression evaluation plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Revenue Forecasting Model Evaluation", fontsize=14, fontweight="bold")

# 1. Actual vs Predicted
axes[0].scatter(y_test, y_pred_best, alpha=0.3, color="#3498db", s=20)
min_val = min(y_test.min(), y_pred_best.min())
max_val = max(y_test.max(), y_pred_best.max())
axes[0].plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect Fit")
axes[0].set_title(f"Actual vs Predicted Revenue ({best_name})")
axes[0].set_xlabel("Actual Revenue ($)")
axes[0].set_ylabel("Predicted Revenue ($)")
axes[0].legend()
axes[0].grid(alpha=0.3)

# 2. Residuals Plot
residuals = y_test - y_pred_best
axes[1].scatter(y_pred_best, residuals, alpha=0.3, color="#e74c3c", s=20)
axes[1].axhline(y=0, color="black", linestyle="--", lw=2)
axes[1].set_title("Residuals Plot")
axes[1].set_xlabel("Predicted Revenue ($)")
axes[1].set_ylabel("Residuals ($)")
axes[1].grid(alpha=0.3)

# 3. Residual Distribution
axes[2].hist(residuals, bins=50, color="#9b59b6", edgecolor="white", alpha=0.8)
axes[2].axvline(x=0, color="red", linestyle="--", lw=2)
axes[2].set_title("Residual Distribution")
axes[2].set_xlabel("Residual ($)")
axes[2].set_ylabel("Count")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/plots/06_revenue_model_evaluation.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Regression evaluation plot saved")

# Feature Importance Plot
fig, ax = plt.subplots(figsize=(10, 8))
feat_imp = pd.Series(best_reg.feature_importances_, index=reg_features).sort_values()
feat_imp.tail(15).plot(kind="barh", ax=ax, color="#27ae60", edgecolor="black")
ax.set_title(f"Revenue Model Feature Importance ({best_name})", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("outputs/plots/07_revenue_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Feature importance plot saved")

# ─────────────────────────────────────────────────────────────────────────────
# Save Model + Predictions to Master Dataset
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Saving model and revenue predictions...")

joblib.dump(xgb_reg, "models/revenue_model_xgboost.pkl")
joblib.dump(gb_reg,  "models/revenue_model_gbm.pkl")

# Predict on all customers
df_master  = pd.read_csv("data/processed/master_customer_dataset.csv")
scaler_reg = joblib.load("models/scaler_regression.pkl")

X_all = df_master[reg_features].fillna(df_master[reg_features].median())
X_all_s = scaler_reg.transform(X_all)
rev_preds = best_reg.predict(X_all_s)

df_master["Predicted_Next_Quarter_Revenue"] = np.maximum(rev_preds, 0).round(2)

# Revenue Potential Score (0–1 normalized)
df_master["Revenue_Potential_Score"] = (
    df_master["Predicted_Next_Quarter_Revenue"] /
    df_master["Predicted_Next_Quarter_Revenue"].max()
).round(4)

df_master.to_csv("data/processed/master_customer_dataset.csv", index=False)

print(f"  ✓ Revenue model saved:     models/revenue_model_xgboost.pkl")
print(f"  ✓ Revenue predictions added to master dataset")

print("\n[PHASE 5 COMPLETE] Revenue Forecasting Model done.")
print(f"\n  Best Model : {best_name}")
print(f"  MAE        : ${mae_xgb if best_name=='XGBoost' else mae_gb:,.2f}")
print(f"  RMSE       : ${rmse_xgb if best_name=='XGBoost' else rmse_gb:,.2f}")
print(f"  R² Score   : {r2_xgb if best_name=='XGBoost' else r2_gb:.4f}")
