"""
=============================================================================
Phase 3: Data Preprocessing & Feature Engineering
Enterprise AI-Powered Customer Analytics - Salesforce/Zoho CRM
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import warnings
import os

warnings.filterwarnings("ignore")
np.random.seed(42)

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)

print("=" * 70)
print("  Phase 3: Data Preprocessing & Feature Engineering")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Load Raw Data
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Loading raw datasets...")

fact_customers   = pd.read_csv("data/raw/fact_customers.csv", parse_dates=["Signup_Date"])
fact_transactions = pd.read_csv("data/raw/fact_transactions.csv")
fact_usage        = pd.read_csv("data/raw/fact_usage_monthly.csv")
fact_engagement   = pd.read_csv("data/raw/fact_engagement_events.csv")

print(f"  ✓ Customers      : {fact_customers.shape}")
print(f"  ✓ Transactions   : {fact_transactions.shape}")
print(f"  ✓ Usage Monthly  : {fact_usage.shape}")
print(f"  ✓ Engagement     : {fact_engagement.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Aggregate Transaction Features
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Aggregating transaction features per customer...")

tx_agg = fact_transactions.groupby("Customer_ID").agg(
    Total_Revenue       = ("Revenue_Amount", "sum"),
    Avg_Revenue         = ("Revenue_Amount", "mean"),
    Max_Revenue         = ("Revenue_Amount", "max"),
    Min_Revenue         = ("Revenue_Amount", "min"),
    Revenue_Std         = ("Revenue_Amount", "std"),
    Num_Transactions    = ("Transaction_ID", "count"),
    Num_Renewals        = ("Renewal_Flag", "sum"),
    Paid_Count          = ("Payment_Status", lambda x: (x == "Paid").sum()),
    Failed_Count        = ("Payment_Status", lambda x: (x == "Failed").sum()),
    Pending_Count       = ("Payment_Status", lambda x: (x == "Pending").sum()),
).reset_index()

# Derived: Payment Reliability Score
tx_agg["Payment_Reliability"] = tx_agg["Paid_Count"] / tx_agg["Num_Transactions"].clip(lower=1)
tx_agg["Renewal_Rate"]         = tx_agg["Num_Renewals"] / tx_agg["Num_Transactions"].clip(lower=1)
tx_agg["Revenue_Std"]          = tx_agg["Revenue_Std"].fillna(0)

# Next quarter revenue target = Avg_Revenue * 3 * multiplier
np.random.seed(42)
tx_agg["Next_Quarter_Revenue"] = (
    tx_agg["Avg_Revenue"] * 3 * np.random.uniform(0.7, 1.4, len(tx_agg))
).round(2)

print(f"  ✓ Transaction aggregates: {tx_agg.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Aggregate Usage Features
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Aggregating usage features per customer...")

usage_agg = fact_usage.groupby("Customer_ID").agg(
    Avg_Login_Count         = ("Login_Count", "mean"),
    Avg_Feature_Usage       = ("Feature_Usage_Count", "mean"),
    Avg_Active_Days         = ("Active_Days", "mean"),
    Avg_Usage_Intensity     = ("Usage_Intensity_Score", "mean"),
    Max_Usage_Intensity     = ("Usage_Intensity_Score", "max"),
    Total_Logins            = ("Login_Count", "sum"),
    Usage_Trend             = ("Usage_Intensity_Score", lambda x: x.iloc[-1] - x.iloc[0]
                                                                   if len(x) > 1 else 0),
).reset_index()

print(f"  ✓ Usage aggregates: {usage_agg.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Merge All Features
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] Merging all feature tables...")

df = fact_customers.merge(tx_agg, on="Customer_ID", how="left")
df = df.merge(usage_agg, on="Customer_ID", how="left")
df = df.merge(fact_engagement[["Customer_ID", "Support_Tickets",
                                 "Email_Opens", "Webinar_Attendance",
                                 "Engagement_Score"]], on="Customer_ID", how="left")

print(f"  ✓ Merged dataset shape: {df.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5] Feature engineering...")

# Revenue per month
df["Revenue_Per_Month"] = df["Total_Revenue"] / df["Tenure"].clip(lower=1)

# Support intensity
df["Support_Intensity"] = df["Support_Tickets"] / df["Tenure"].clip(lower=1)

# Engagement-to-support ratio
df["Eng_Support_Ratio"] = df["Engagement_Score"] / (df["Support_Tickets"] + 1)

# Customer Value Score (composite)
df["Customer_Value_Score"] = (
    0.4 * df["Total_Revenue"] / df["Total_Revenue"].max() +
    0.3 * df["Engagement_Score"] / df["Engagement_Score"].max() +
    0.2 * df["Renewal_Rate"] +
    0.1 * df["Avg_Usage_Intensity"] / df["Avg_Usage_Intensity"].max()
).round(4)

print(f"  ✓ Engineered features added")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: Handle Missing Values
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Handling missing values...")

# Fill numeric NaNs with median
numeric_cols = df.select_dtypes(include=[np.number]).columns
before_null = df[numeric_cols].isnull().sum().sum()
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
after_null = df[numeric_cols].isnull().sum().sum()
print(f"  ✓ Null values fixed: {before_null} → {after_null}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: Encoding
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7] Encoding categorical variables...")

cat_cols = ["Subscription_Type", "Industry", "Country", "Region",
            "Market_Type", "Product"]

le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + "_Enc"] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

joblib.dump(le_dict, "models/label_encoders.pkl")
print(f"  ✓ Label encoders saved for {len(cat_cols)} columns")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 8: Correlation Analysis
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8] Correlation analysis...")

numeric_feature_cols = [
    "Tenure", "Total_Revenue", "Avg_Revenue", "Revenue_Std", "Num_Transactions",
    "Payment_Reliability", "Renewal_Rate", "Avg_Login_Count", "Avg_Feature_Usage",
    "Avg_Active_Days", "Avg_Usage_Intensity", "Usage_Trend", "Support_Tickets",
    "Email_Opens", "Webinar_Attendance", "Engagement_Score", "Revenue_Per_Month",
    "Support_Intensity", "Customer_Value_Score", "Churn"
]

corr_matrix = df[numeric_feature_cols].corr()

plt.figure(figsize=(16, 12))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=False, cmap="RdYlGn", center=0,
            linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/plots/02_correlation_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Correlation plot saved")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 9: Define Feature Sets
# ─────────────────────────────────────────────────────────────────────────────
print("\n[9] Defining model feature sets...")

# ── Classification features ───────────────────────────────────────────────────
clf_features = [
    "Tenure", "Subscription_Type_Enc", "Industry_Enc", "Market_Type_Enc", "Product_Enc",
    "Avg_Revenue", "Revenue_Std", "Num_Transactions", "Payment_Reliability", "Renewal_Rate",
    "Failed_Count", "Avg_Login_Count", "Avg_Feature_Usage", "Avg_Active_Days",
    "Avg_Usage_Intensity", "Usage_Trend", "Support_Tickets", "Email_Opens",
    "Webinar_Attendance", "Engagement_Score", "Revenue_Per_Month", "Support_Intensity",
    "Eng_Support_Ratio", "Customer_Value_Score"
]

# ── Regression features ───────────────────────────────────────────────────────
reg_features = [
    "Tenure", "Subscription_Type_Enc", "Industry_Enc", "Market_Type_Enc", "Product_Enc",
    "Total_Revenue", "Avg_Revenue", "Max_Revenue", "Revenue_Std", "Num_Transactions",
    "Payment_Reliability", "Renewal_Rate", "Avg_Login_Count", "Avg_Feature_Usage",
    "Avg_Active_Days", "Avg_Usage_Intensity", "Engagement_Score", "Revenue_Per_Month",
    "Customer_Value_Score"
]

# ── Clustering features ───────────────────────────────────────────────────────
clus_features = [
    "Avg_Usage_Intensity", "Engagement_Score", "Total_Revenue",
    "Tenure", "Support_Tickets", "Renewal_Rate", "Customer_Value_Score",
    "Payment_Reliability"
]

# ─────────────────────────────────────────────────────────────────────────────
# STEP 10: Train-Test Split + Scaling
# ─────────────────────────────────────────────────────────────────────────────
print("\n[10] Train-test split and scaling...")

# Classification
X_clf = df[clf_features].copy()
y_clf = df["Churn"].copy()

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

scaler_clf = StandardScaler()
X_train_clf_s = scaler_clf.fit_transform(X_train_clf)
X_test_clf_s  = scaler_clf.transform(X_test_clf)

# Apply SMOTE on training set only
print(f"\n  Before SMOTE: {dict(y_train_clf.value_counts())}")
smote = SMOTE(random_state=42)
X_train_clf_sm, y_train_clf_sm = smote.fit_resample(X_train_clf_s, y_train_clf)
print(f"  After  SMOTE: {dict(pd.Series(y_train_clf_sm).value_counts())}")

# Regression
X_reg = df[reg_features].copy()
y_reg = df["Next_Quarter_Revenue"].copy()

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

scaler_reg = StandardScaler()
X_train_reg_s = scaler_reg.fit_transform(X_train_reg)
X_test_reg_s  = scaler_reg.transform(X_test_reg)

# Clustering
X_clus = df[clus_features].copy()
scaler_clus = StandardScaler()
X_clus_s = scaler_clus.fit_transform(X_clus)

# Save scalers
joblib.dump(scaler_clf,  "models/scaler_classification.pkl")
joblib.dump(scaler_reg,  "models/scaler_regression.pkl")
joblib.dump(scaler_clus, "models/scaler_clustering.pkl")

# Save processed splits
np.save("data/processed/X_train_clf.npy",    X_train_clf_sm)
np.save("data/processed/y_train_clf.npy",    y_train_clf_sm)
np.save("data/processed/X_test_clf.npy",     X_test_clf_s)
np.save("data/processed/y_test_clf.npy",     y_test_clf.values)

np.save("data/processed/X_train_reg.npy",    X_train_reg_s)
np.save("data/processed/y_train_reg.npy",    y_train_reg.values)
np.save("data/processed/X_test_reg.npy",     X_test_reg_s)
np.save("data/processed/y_test_reg.npy",     y_test_reg.values)

np.save("data/processed/X_clustering.npy",   X_clus_s)

# Save full merged dataset
df.to_csv("data/processed/master_customer_dataset.csv", index=False)

# Save feature lists
import json
feature_config = {
    "clf_features": clf_features,
    "reg_features": reg_features,
    "clus_features": clus_features
}
with open("data/processed/feature_config.json", "w") as f:
    json.dump(feature_config, f, indent=2)

print("\n  ✓ All preprocessed data saved to data/processed/")
print(f"  Classification Train: {X_train_clf_sm.shape}, Test: {X_test_clf_s.shape}")
print(f"  Regression    Train : {X_train_reg_s.shape}, Test: {X_test_reg_s.shape}")
print(f"  Clustering    Data  : {X_clus_s.shape}")
print("\n[PHASE 3 COMPLETE] Preprocessing & Feature Engineering done.")
