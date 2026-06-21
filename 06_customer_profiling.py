"""
=============================================================================
Phase 7: Customer Profiling & Intelligence Fusion
Enterprise AI-Powered Customer Analytics - Salesforce/Zoho CRM
=============================================================================
"""

import pandas as pd
import numpy as np
import json
import os
import warnings

warnings.filterwarnings("ignore")
np.random.seed(42)

print("=" * 70)
print("  Phase 7: Customer Profiling & Intelligence Fusion")
print("=" * 70)

os.makedirs("outputs/profiles", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load Master Dataset
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Loading master customer dataset...")

df = pd.read_csv("data/processed/master_customer_dataset.csv")
print(f"  ✓ Loaded {len(df):,} customer records")
print(f"  ✓ Columns available: {len(df.columns)}")

# Verify required columns
required = ["Customer_ID", "Churn_Probability", "Churn_Risk_Label",
            "Predicted_Next_Quarter_Revenue", "Revenue_Potential_Score",
            "Cluster_ID", "Segment_Label", "Customer_Value_Score"]
missing = [c for c in required if c not in df.columns]
if missing:
    print(f"  ⚠ Missing columns: {missing}")
else:
    print("  ✓ All required columns present")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Compute Composite Risk & Opportunity Scores
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Computing composite scores...")

# Risk Score = weighted combination of churn prob + support intensity
df["Risk_Score"] = (
    0.6 * df["Churn_Probability"] +
    0.2 * (df["Support_Tickets"] / df["Support_Tickets"].max()) +
    0.2 * (1 - df["Renewal_Rate"])
).round(4)

# Opportunity Score = revenue potential * (1 - churn risk)
df["Opportunity_Score"] = (
    0.5 * df["Revenue_Potential_Score"] +
    0.3 * (1 - df["Churn_Probability"]) +
    0.2 * df["Customer_Value_Score"]
).round(4)

# Priority Tier
def assign_priority(row):
    if row["Risk_Score"] > 0.6 and row["Opportunity_Score"] > 0.5:
        return "Critical — Immediate Action"
    elif row["Risk_Score"] > 0.5:
        return "High Risk — Retention Focus"
    elif row["Opportunity_Score"] > 0.6:
        return "High Opportunity — Upsell Focus"
    elif row["Risk_Score"] < 0.3 and row["Opportunity_Score"] > 0.4:
        return "Stable — Nurture & Expand"
    else:
        return "Standard — Monitor"

df["Priority_Tier"] = df.apply(assign_priority, axis=1)

# Engagement Level
df["Engagement_Level"] = pd.cut(
    df["Engagement_Score"],
    bins=[0, 2, 5, 8, 999],
    labels=["Low", "Medium", "High", "Very High"]
)

print(f"  ✓ Risk Score     — mean: {df['Risk_Score'].mean():.3f}")
print(f"  ✓ Opportunity Score — mean: {df['Opportunity_Score'].mean():.3f}")
print(f"\n  Priority Tier Distribution:")
for tier, count in df["Priority_Tier"].value_counts().items():
    print(f"    {tier:<40}: {count:,}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Build JSON Intelligence Profiles
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Building customer intelligence profiles...")

def build_profile(row):
    """Build a structured JSON profile for a customer."""

    # Determine key churn drivers (rule-based from features)
    churn_drivers = []
    if row.get("Support_Tickets", 0) > 5:
        churn_drivers.append("High support ticket volume")
    if row.get("Avg_Usage_Intensity", 1) < 0.5:
        churn_drivers.append("Low product usage intensity")
    if row.get("Email_Opens", 0) < 5:
        churn_drivers.append("Low email engagement")
    if row.get("Renewal_Rate", 1) < 0.5:
        churn_drivers.append("Low renewal rate")
    if row.get("Payment_Reliability", 1) < 0.7:
        churn_drivers.append("Irregular payment behavior")
    if row.get("Usage_Trend", 0) < -0.5:
        churn_drivers.append("Declining usage trend")
    if not churn_drivers:
        churn_drivers.append("No significant churn signals detected")

    # Revenue drivers
    rev_drivers = []
    if row.get("Customer_Value_Score", 0) > 0.7:
        rev_drivers.append("High overall customer value")
    if row.get("Webinar_Attendance", 0) > 3:
        rev_drivers.append("Active in product webinars")
    if row.get("Avg_Feature_Usage", 0) > 20:
        rev_drivers.append("Heavy feature adoption")
    if row.get("Subscription_Type", "") == "Annual":
        rev_drivers.append("Annual subscription (stable revenue)")
    if not rev_drivers:
        rev_drivers.append("Standard revenue contribution")

    profile = {
        "customer_id": row["Customer_ID"],
        "profile_generated_at": "2024-01-01T00:00:00Z",
        "demographics": {
            "industry": str(row.get("Industry", "Unknown")),
            "country": str(row.get("Country", "Unknown")),
            "region": str(row.get("Region", "Unknown")),
            "market_type": str(row.get("Market_Type", "Unknown")),
            "product": str(row.get("Product", "Unknown")),
            "subscription_type": str(row.get("Subscription_Type", "Unknown")),
            "tenure_months": int(row.get("Tenure", 0))
        },
        "churn_intelligence": {
            "churn_probability": round(float(row.get("Churn_Probability", 0)), 4),
            "churn_risk_label": str(row.get("Churn_Risk_Label", "Unknown")),
            "churn_drivers": churn_drivers,
            "actual_churn": int(row.get("Churn", 0))
        },
        "revenue_intelligence": {
            "total_historical_revenue": round(float(row.get("Total_Revenue", 0)), 2),
            "avg_monthly_revenue": round(float(row.get("Revenue_Per_Month", 0)), 2),
            "predicted_next_quarter_revenue": round(float(row.get("Predicted_Next_Quarter_Revenue", 0)), 2),
            "revenue_potential_score": round(float(row.get("Revenue_Potential_Score", 0)), 4),
            "revenue_drivers": rev_drivers,
            "payment_reliability": round(float(row.get("Payment_Reliability", 0)), 3),
            "renewal_rate": round(float(row.get("Renewal_Rate", 0)), 3)
        },
        "behavioral_intelligence": {
            "cluster_id": int(row.get("Cluster_ID", 0)),
            "segment_label": str(row.get("Segment_Label", "Unknown")),
            "engagement_score": round(float(row.get("Engagement_Score", 0)), 3),
            "engagement_level": str(row.get("Engagement_Level", "Unknown")),
            "avg_login_count": round(float(row.get("Avg_Login_Count", 0)), 1),
            "avg_feature_usage": round(float(row.get("Avg_Feature_Usage", 0)), 1),
            "support_tickets": int(row.get("Support_Tickets", 0)),
            "webinar_attendance": int(row.get("Webinar_Attendance", 0)),
            "usage_trend": round(float(row.get("Usage_Trend", 0)), 4)
        },
        "composite_scores": {
            "customer_value_score": round(float(row.get("Customer_Value_Score", 0)), 4),
            "risk_score": round(float(row.get("Risk_Score", 0)), 4),
            "opportunity_score": round(float(row.get("Opportunity_Score", 0)), 4),
            "priority_tier": str(row.get("Priority_Tier", "Standard"))
        }
    }
    return profile

# Build profiles for all customers
print("  Building profiles...")
all_profiles = []
for _, row in df.iterrows():
    all_profiles.append(build_profile(row))

# Save all profiles as JSON
with open("outputs/profiles/all_customer_profiles.json", "w") as f:
    json.dump(all_profiles, f, indent=2)

# Save a sample of 20 profiles individually
sample_ids = df["Customer_ID"].sample(20, random_state=42).tolist()
sample_profiles = [p for p in all_profiles if p["customer_id"] in sample_ids]
with open("outputs/profiles/sample_profiles.json", "w") as f:
    json.dump(sample_profiles, f, indent=2)

print(f"  ✓ Built {len(all_profiles):,} customer intelligence profiles")
print(f"  ✓ All profiles saved: outputs/profiles/all_customer_profiles.json")
print(f"  ✓ Sample profiles:    outputs/profiles/sample_profiles.json")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Save Updated Master Dataset
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4] Saving updated master dataset...")
df.to_csv("data/processed/master_customer_dataset.csv", index=False)

# Executive Summary Table
exec_summary = pd.DataFrame({
    "Metric": [
        "Total Customers",
        "Churned Customers",
        "Overall Churn Rate (%)",
        "Avg Churn Probability",
        "Avg Predicted Q Revenue ($)",
        "Total Predicted Q Revenue ($)",
        "Champions Segment",
        "High Risk Segment",
        "Critical Priority Customers",
        "Avg Customer Value Score",
        "Avg Risk Score",
        "Avg Opportunity Score"
    ],
    "Value": [
        f"{len(df):,}",
        f"{df['Churn'].sum():,}",
        f"{df['Churn'].mean()*100:.1f}%",
        f"{df['Churn_Probability'].mean():.3f}",
        f"${df['Predicted_Next_Quarter_Revenue'].mean():,.2f}",
        f"${df['Predicted_Next_Quarter_Revenue'].sum():,.0f}",
        f"{(df['Segment_Label']=='Champions').sum():,}",
        f"{(df['Segment_Label']=='High Risk').sum():,}",
        f"{(df['Priority_Tier']=='Critical — Immediate Action').sum():,}",
        f"{df['Customer_Value_Score'].mean():.3f}",
        f"{df['Risk_Score'].mean():.3f}",
        f"{df['Opportunity_Score'].mean():.3f}"
    ]
})
exec_summary.to_csv("outputs/reports/executive_summary.csv", index=False)
print("  ✓ Executive summary saved: outputs/reports/executive_summary.csv")

print("\n[PHASE 7 COMPLETE] Customer Intelligence Profiles Built.")
print("\n  Executive Summary:")
print(exec_summary.to_string(index=False))
