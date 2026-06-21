"""
=============================================================================
Phase 4: Churn Prediction Model (Classification)
Enterprise AI-Powered Customer Analytics - Salesforce/Zoho CRM
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json, joblib, warnings

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              roc_curve, classification_report)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.inspection import permutation_importance
import xgboost as xgb
import shap

warnings.filterwarnings("ignore")
np.random.seed(42)

print("=" * 70)
print("  Phase 4: Churn Prediction Model (Classification)")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Loading preprocessed data...")

X_train = np.load("data/processed/X_train_clf.npy")
y_train = np.load("data/processed/y_train_clf.npy")
X_test  = np.load("data/processed/X_test_clf.npy")
y_test  = np.load("data/processed/y_test_clf.npy")

with open("data/processed/feature_config.json") as f:
    features = json.load(f)
clf_features = features["clf_features"]

print(f"  ✓ Train: {X_train.shape} | Test: {X_test.shape}")
print(f"  ✓ Class distribution (train): {dict(zip(*np.unique(y_train, return_counts=True)))}")

# ─────────────────────────────────────────────────────────────────────────────
# Model 1: XGBoost Classifier
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Training XGBoost Classifier...")

xgb_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)
xgb_model.fit(X_train, y_train)

y_pred_xgb  = xgb_model.predict(X_test)
y_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]

acc_xgb  = accuracy_score(y_test, y_pred_xgb)
prec_xgb = precision_score(y_test, y_pred_xgb)
rec_xgb  = recall_score(y_test, y_pred_xgb)
f1_xgb   = f1_score(y_test, y_pred_xgb)
auc_xgb  = roc_auc_score(y_test, y_proba_xgb)

print(f"\n  XGBoost Results:")
print(f"  {'Accuracy':<20}: {acc_xgb:.4f}")
print(f"  {'Precision':<20}: {prec_xgb:.4f}")
print(f"  {'Recall':<20}: {rec_xgb:.4f}")
print(f"  {'F1-Score':<20}: {f1_xgb:.4f}")
print(f"  {'ROC-AUC':<20}: {auc_xgb:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Model 2: Gradient Boosting Classifier (for comparison)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Training Gradient Boosting Classifier...")

gb_model = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42
)
gb_model.fit(X_train, y_train)

y_pred_gb  = gb_model.predict(X_test)
y_proba_gb = gb_model.predict_proba(X_test)[:, 1]

acc_gb  = accuracy_score(y_test, y_pred_gb)
prec_gb = precision_score(y_test, y_pred_gb)
rec_gb  = recall_score(y_test, y_pred_gb)
f1_gb   = f1_score(y_test, y_pred_gb)
auc_gb  = roc_auc_score(y_test, y_proba_gb)

print(f"\n  GradientBoosting Results:")
print(f"  {'Accuracy':<20}: {acc_gb:.4f}")
print(f"  {'Precision':<20}: {prec_gb:.4f}")
print(f"  {'Recall':<20}: {rec_gb:.4f}")
print(f"  {'F1-Score':<20}: {f1_gb:.4f}")
print(f"  {'ROC-AUC':<20}: {auc_gb:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Cross-Validation
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] Cross-Validation (5-fold Stratified)...")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores_xgb = cross_val_score(xgb_model, X_train, y_train, cv=cv,
                                  scoring="roc_auc", n_jobs=-1)
cv_scores_gb  = cross_val_score(gb_model,  X_train, y_train, cv=cv,
                                  scoring="roc_auc", n_jobs=-1)

print(f"  XGBoost  CV ROC-AUC: {cv_scores_xgb.mean():.4f} ± {cv_scores_xgb.std():.4f}")
print(f"  GBoost   CV ROC-AUC: {cv_scores_gb.mean():.4f}  ± {cv_scores_gb.std():.4f}")

# Best model = XGBoost
best_model   = xgb_model
y_pred_best  = y_pred_xgb
y_proba_best = y_proba_xgb

# ─────────────────────────────────────────────────────────────────────────────
# Model Visualizations
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] Generating evaluation plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Churn Prediction Model Evaluation", fontsize=14, fontweight="bold")

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=["Active", "Churned"],
            yticklabels=["Active", "Churned"])
axes[0].set_title("Confusion Matrix (XGBoost)")
axes[0].set_ylabel("Actual")
axes[0].set_xlabel("Predicted")

# 2. ROC Curves
for name, proba, color in [
    ("XGBoost", y_proba_xgb, "#e74c3c"),
    ("GradientBoosting", y_proba_gb, "#3498db")
]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc_val = roc_auc_score(y_test, proba)
    axes[1].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", color=color, lw=2)
axes[1].plot([0, 1], [0, 1], "k--", lw=1)
axes[1].set_title("ROC Curves — Model Comparison")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].legend()
axes[1].grid(alpha=0.3)

# 3. Model Metric Comparison
metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
xgb_vals = [acc_xgb, prec_xgb, rec_xgb, f1_xgb, auc_xgb]
gb_vals  = [acc_gb,  prec_gb,  rec_gb,  f1_gb,  auc_gb]
x = np.arange(len(metrics))
w = 0.35
axes[2].bar(x - w/2, xgb_vals, w, label="XGBoost",        color="#e74c3c", edgecolor="black")
axes[2].bar(x + w/2, gb_vals,  w, label="GradientBoosting",color="#3498db", edgecolor="black")
axes[2].set_xticks(x)
axes[2].set_xticklabels(metrics, rotation=15)
axes[2].set_ylim(0, 1.05)
axes[2].set_title("Metric Comparison")
axes[2].legend()
axes[2].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("outputs/plots/03_churn_model_evaluation.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Evaluation plot saved")

# ─────────────────────────────────────────────────────────────────────────────
# SHAP Explainability
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Computing SHAP values (Explainable AI)...")

explainer  = shap.TreeExplainer(best_model)
sample_idx = np.random.choice(len(X_test), min(500, len(X_test)), replace=False)
shap_values = explainer.shap_values(X_test[sample_idx])

# Handle multi-output SHAP (binary classification)
if isinstance(shap_values, list):
    shap_vals_plot = shap_values[1]
else:
    shap_vals_plot = shap_values

# SHAP Summary Plot (Bar)
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_vals_plot, X_test[sample_idx],
    feature_names=clf_features,
    plot_type="bar",
    show=False,
    max_display=15
)
plt.title("SHAP Feature Importance — Churn Prediction", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/plots/04_shap_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# SHAP Beeswarm Plot
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_vals_plot, X_test[sample_idx],
    feature_names=clf_features,
    show=False,
    max_display=15
)
plt.title("SHAP Beeswarm Plot — Churn Drivers", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/plots/05_shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ SHAP plots saved")

# ─────────────────────────────────────────────────────────────────────────────
# Save Model + Predictions
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7] Saving model and churn predictions...")

joblib.dump(best_model, "models/churn_model_xgboost.pkl")
joblib.dump(gb_model,   "models/churn_model_gbm.pkl")

# Generate predictions for ALL customers
df_master = pd.read_csv("data/processed/master_customer_dataset.csv")
scaler_clf = joblib.load("models/scaler_classification.pkl")

X_all = df_master[clf_features].fillna(df_master[clf_features].median())
X_all_s = scaler_clf.transform(X_all)
churn_probas = best_model.predict_proba(X_all_s)[:, 1]

df_master["Churn_Probability"] = churn_probas.round(4)
df_master["Churn_Risk_Label"]  = pd.cut(
    churn_probas,
    bins=[0, 0.3, 0.6, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)
df_master.to_csv("data/processed/master_customer_dataset.csv", index=False)

print(f"  ✓ XGBoost model saved:     models/churn_model_xgboost.pkl")
print(f"  ✓ Churn probabilities added to master dataset")

print("\n[PHASE 4 COMPLETE] Churn Prediction Model done.")
print(f"\n  Best Model  : XGBoost")
print(f"  Accuracy    : {acc_xgb:.4f}")
print(f"  F1-Score    : {f1_xgb:.4f}")
print(f"  ROC-AUC     : {auc_xgb:.4f}")
print("\n" + "─" * 50)
print(classification_report(y_test, y_pred_best, target_names=["Active", "Churned"]))
