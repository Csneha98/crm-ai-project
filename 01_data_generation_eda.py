"""
=============================================================================
Phase 1 & 2: Data Generation + Exploratory Data Analysis
Enterprise AI-Powered Customer Analytics - Salesforce/Zoho CRM
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os

warnings.filterwarnings('ignore')
np.random.seed(42)

# Create output directories
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

print("=" * 70)
print("  ENTERPRISE AI - CRM CUSTOMER ANALYTICS SYSTEM")
print("  Phase 1 & 2: Data Generation & Exploratory Data Analysis")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Generate Synthetic CRM Dataset
# ─────────────────────────────────────────────────────────────────────────────

N = 5000  # Number of customers

print(f"\n[INFO] Generating {N} synthetic CRM customer records...")

# Dimension: Industry
industries = ["Technology", "Healthcare", "Finance", "Retail", "Manufacturing",
              "Education", "Media", "Logistics"]
industry_ids = list(range(1, len(industries) + 1))

# Dimension: Geography
countries = ["USA", "UK", "India", "Germany", "Canada", "Australia", "Brazil", "France"]
regions   = ["North America", "Europe", "Asia", "Europe", "North America",
             "Oceania", "South America", "Europe"]
markets   = ["Enterprise", "Mid-Market", "SMB"]

# Dimension: Product
products = ["CRM Pro", "CRM Starter", "Analytics Suite", "Support Hub", "Marketing Cloud"]
categories = ["CRM", "CRM", "Analytics", "Support", "Marketing"]
pricing_tiers = ["Premium", "Basic", "Premium", "Standard", "Premium"]

# ── fact_customers ────────────────────────────────────────────────────────────
signup_dates = [
    datetime(2019, 1, 1) + timedelta(days=int(np.random.randint(0, 1460)))
    for _ in range(N)
]
tenures = [(datetime(2023, 12, 31) - sd).days // 30 for sd in signup_dates]

sub_types     = np.random.choice(["Monthly", "Annual", "Bi-Annual"], N, p=[0.3, 0.5, 0.2])
industry_col  = np.random.choice(industries, N)
geo_country   = np.random.choice(countries, N)
geo_region    = [regions[countries.index(c)] for c in geo_country]
market_type   = np.random.choice(markets, N, p=[0.3, 0.4, 0.3])
product_col   = np.random.choice(products, N)

# Churn logic: influenced by tenure, sub_type, industry
churn_prob = np.where(np.array(tenures) < 6, 0.45,
             np.where(np.array(tenures) < 12, 0.30,
             np.where(np.array(tenures) < 24, 0.15, 0.08)))
churn_prob += np.where(sub_types == "Monthly", 0.10, -0.05)
churn_prob = np.clip(churn_prob, 0.02, 0.90)
churn = (np.random.rand(N) < churn_prob).astype(int)

current_status = np.where(churn == 1, "Churned", "Active")

fact_customers = pd.DataFrame({
    "Customer_ID": [f"CUST{str(i).zfill(5)}" for i in range(1, N+1)],
    "Signup_Date": signup_dates,
    "Subscription_Type": sub_types,
    "Industry": industry_col,
    "Country": geo_country,
    "Region": geo_region,
    "Market_Type": market_type,
    "Product": product_col,
    "Tenure": tenures,
    "Current_Status": current_status,
    "Churn": churn
})

# ── fact_transactions ─────────────────────────────────────────────────────────
# Revenue depends on subscription type and product
base_revenue = {"Monthly": 150, "Annual": 1200, "Bi-Annual": 2000}
product_multiplier = {"CRM Pro": 1.5, "CRM Starter": 0.8, "Analytics Suite": 1.3,
                      "Support Hub": 1.0, "Marketing Cloud": 1.4}

revenues, payment_statuses, renewal_flags = [], [], []
cust_ids_tx = []

for _, row in fact_customers.iterrows():
    n_tx = np.random.randint(3, 15)
    base = base_revenue[row["Subscription_Type"]] * product_multiplier[row["Product"]]
    for t in range(n_tx):
        rev = base * np.random.uniform(0.8, 1.3) + np.random.normal(0, 50)
        rev = max(50, rev)
        # Churned customers have lower / irregular payments
        if row["Churn"] == 1 and t > n_tx // 2:
            rev *= np.random.uniform(0.3, 0.8)
        pay_status = np.random.choice(["Paid", "Pending", "Failed"],
                                       p=[0.80, 0.12, 0.08] if row["Churn"] == 0 else [0.55, 0.25, 0.20])
        renewal = 1 if (pay_status == "Paid" and np.random.rand() > 0.15) else 0
        revenues.append(round(rev, 2))
        payment_statuses.append(pay_status)
        renewal_flags.append(renewal)
        cust_ids_tx.append(row["Customer_ID"])

fact_transactions = pd.DataFrame({
    "Transaction_ID": [f"TXN{str(i).zfill(6)}" for i in range(1, len(cust_ids_tx)+1)],
    "Customer_ID": cust_ids_tx,
    "Transaction_Date": pd.to_datetime("2023-01-01") + pd.to_timedelta(
        np.random.randint(0, 365, len(cust_ids_tx)), unit="D"),
    "Revenue_Amount": revenues,
    "Payment_Status": payment_statuses,
    "Subscription_Plan": [fact_customers.set_index("Customer_ID").loc[c, "Subscription_Type"]
                           for c in cust_ids_tx],
    "Renewal_Flag": renewal_flags
})

# ── fact_usage_monthly ────────────────────────────────────────────────────────
months = list(range(1, 13))
usage_records = []
for _, row in fact_customers.iterrows():
    for m in months:
        if row["Churn"] == 1 and m > 8:
            logins = max(0, int(np.random.poisson(2)))
            feature_use = max(0, int(np.random.poisson(3)))
            active_days = max(0, int(np.random.poisson(3)))
        else:
            logins = max(1, int(np.random.poisson(18)))
            feature_use = max(1, int(np.random.poisson(25)))
            active_days = max(1, int(np.random.poisson(15)))
        intensity = round((logins * 0.3 + feature_use * 0.4 + active_days * 0.3) / 10, 3)
        usage_records.append([row["Customer_ID"], m, logins, feature_use, active_days, intensity])

fact_usage = pd.DataFrame(usage_records,
    columns=["Customer_ID", "Month", "Login_Count", "Feature_Usage_Count",
             "Active_Days", "Usage_Intensity_Score"])

# ── fact_engagement_events ────────────────────────────────────────────────────
eng_records = []
for _, row in fact_customers.iterrows():
    tickets = np.random.poisson(6 if row["Churn"] == 1 else 2)
    email_opens = np.random.poisson(3 if row["Churn"] == 1 else 12)
    webinars = np.random.poisson(1 if row["Churn"] == 1 else 4)
    eng_score = round(
        (email_opens * 0.4 + webinars * 10 - tickets * 2) / 10 + np.random.normal(0, 0.5), 2
    )
    eng_records.append([row["Customer_ID"], "Mixed", tickets, email_opens, webinars,
                         max(0, eng_score)])

fact_engagement = pd.DataFrame(eng_records,
    columns=["Customer_ID", "Event_Type", "Support_Tickets",
             "Email_Opens", "Webinar_Attendance", "Engagement_Score"])

# Save all CSVs
fact_customers.to_csv("data/raw/fact_customers.csv", index=False)
fact_transactions.to_csv("data/raw/fact_transactions.csv", index=False)
fact_usage.to_csv("data/raw/fact_usage_monthly.csv", index=False)
fact_engagement.to_csv("data/raw/fact_engagement_events.csv", index=False)

print(f"  ✓ fact_customers.csv        : {len(fact_customers):,} rows")
print(f"  ✓ fact_transactions.csv     : {len(fact_transactions):,} rows")
print(f"  ✓ fact_usage_monthly.csv    : {len(fact_usage):,} rows")
print(f"  ✓ fact_engagement_events.csv: {len(fact_engagement):,} rows")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Exploratory Data Analysis
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 60)
print("  EXPLORATORY DATA ANALYSIS")
print("─" * 60)

# Basic Stats
print("\n[1] Dataset Shape & Types:")
print(f"  Customers : {fact_customers.shape}")
print(f"  Transactions : {fact_transactions.shape}")

print("\n[2] Churn Distribution:")
churn_counts = fact_customers["Churn"].value_counts()
churn_pct    = fact_customers["Churn"].value_counts(normalize=True) * 100
print(f"  Active  (0): {churn_counts[0]:,}  ({churn_pct[0]:.1f}%)")
print(f"  Churned (1): {churn_counts[1]:,}  ({churn_pct[1]:.1f}%)")

print("\n[3] Revenue Summary:")
rev_summary = fact_transactions.groupby(
    fact_transactions["Customer_ID"].map(
        fact_customers.set_index("Customer_ID")["Churn"]
    )
)["Revenue_Amount"].agg(["mean", "median", "std"])
print(rev_summary.rename(index={0: "Active", 1: "Churned"}))

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("EDA — Enterprise CRM Customer Analytics", fontsize=16, fontweight="bold")

# 1. Churn distribution
axes[0, 0].bar(["Active", "Churned"], churn_counts.values,
               color=["#2ecc71", "#e74c3c"], edgecolor="black", linewidth=1.2)
axes[0, 0].set_title("Churn Distribution")
axes[0, 0].set_ylabel("Count")
for bar, val in zip(axes[0, 0].patches, churn_counts.values):
    axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                    f"{val:,}", ha="center", fontweight="bold")

# 2. Tenure distribution by churn
for churn_val, color, label in zip([0, 1], ["#2ecc71", "#e74c3c"], ["Active", "Churned"]):
    subset = fact_customers[fact_customers["Churn"] == churn_val]["Tenure"]
    axes[0, 1].hist(subset, bins=20, alpha=0.6, color=color, label=label, edgecolor="white")
axes[0, 1].set_title("Tenure Distribution by Churn")
axes[0, 1].set_xlabel("Tenure (months)")
axes[0, 1].legend()

# 3. Churn by subscription type
churn_sub = fact_customers.groupby("Subscription_Type")["Churn"].mean() * 100
axes[0, 2].bar(churn_sub.index, churn_sub.values, color=["#3498db", "#e67e22", "#9b59b6"],
               edgecolor="black")
axes[0, 2].set_title("Churn Rate by Subscription Type (%)")
axes[0, 2].set_ylabel("Churn Rate (%)")

# 4. Engagement score distribution
for churn_val, color, label in zip([0, 1], ["#2ecc71", "#e74c3c"], ["Active", "Churned"]):
    eng_vals = fact_engagement[
        fact_engagement["Customer_ID"].isin(
            fact_customers[fact_customers["Churn"] == churn_val]["Customer_ID"]
        )
    ]["Engagement_Score"]
    axes[1, 0].hist(eng_vals, bins=30, alpha=0.6, color=color, label=label, edgecolor="white")
axes[1, 0].set_title("Engagement Score by Churn")
axes[1, 0].set_xlabel("Engagement Score")
axes[1, 0].legend()

# 5. Revenue by industry
rev_industry = fact_transactions.merge(
    fact_customers[["Customer_ID", "Industry"]], on="Customer_ID"
).groupby("Industry")["Revenue_Amount"].mean().sort_values()
axes[1, 1].barh(rev_industry.index, rev_industry.values, color="#3498db", edgecolor="black")
axes[1, 1].set_title("Avg Revenue by Industry")
axes[1, 1].set_xlabel("Avg Revenue ($)")

# 6. Support tickets vs Churn
avg_tickets = fact_engagement.merge(
    fact_customers[["Customer_ID", "Churn"]], on="Customer_ID"
).groupby("Churn")["Support_Tickets"].mean()
axes[1, 2].bar(["Active", "Churned"], avg_tickets.values, color=["#2ecc71", "#e74c3c"],
               edgecolor="black")
axes[1, 2].set_title("Avg Support Tickets by Churn")
axes[1, 2].set_ylabel("Avg Tickets")

plt.tight_layout()
plt.savefig("outputs/plots/01_eda_overview.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  ✓ EDA plot saved: outputs/plots/01_eda_overview.png")
print("\n[PHASE 1 & 2 COMPLETE] Data generated and EDA done.")
