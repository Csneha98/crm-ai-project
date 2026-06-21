"""
=============================================================================
Phase 8: LLM-Based Automated Insight Generation
Enterprise AI-Powered Customer Analytics - Salesforce/Zoho CRM
=============================================================================
Uses Anthropic Claude API for generating executive-level business insights.
Set ANTHROPIC_API_KEY environment variable before running.
=============================================================================
"""

import json
import os
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Optional: Only import anthropic if available ──────────────────────────────
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    print("  [INFO] anthropic package not installed.")
    print("  Install with: pip install anthropic")
    print("  Running in DEMO MODE with template-based insights.\n")

print("=" * 70)
print("  Phase 8: LLM-Based Automated Insight Generation")
print("=" * 70)

os.makedirs("outputs/insights", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load Customer Profiles
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1] Loading customer profiles...")

with open("outputs/profiles/sample_profiles.json") as f:
    profiles = json.load(f)

print(f"  ✓ Loaded {len(profiles)} customer profiles for insight generation")

# ─────────────────────────────────────────────────────────────────────────────
# Prompt Engineering
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an elite enterprise CRM Business Intelligence Analyst 
working for a Salesforce/Zoho analytics team. Your role is to analyze customer 
intelligence data and generate clear, actionable, executive-level business reports.

Your insights must be:
- Data-driven and directly grounded in the provided metrics
- Written for C-level executives and business leaders (not data scientists)
- Structured with clear sections and bullet points
- Actionable with specific, prioritized recommendations
- Concise yet comprehensive
- Professional and strategic in tone

Never mention raw model outputs or technical terms like "XGBoost" or "SHAP values".
Instead, translate all analytical findings into business language."""


def build_prompt(profile: dict) -> str:
    """Build a structured prompt from customer profile."""

    demo = profile["demographics"]
    churn = profile["churn_intelligence"]
    rev = profile["revenue_intelligence"]
    beh = profile["behavioral_intelligence"]
    comp = profile["composite_scores"]

    prompt = f"""
Analyze the following customer intelligence data and generate an executive-level 
business insight report for Customer ID: {profile['customer_id']}.

=== CUSTOMER PROFILE ===
Industry        : {demo['industry']}
Country         : {demo['country']} ({demo['market_type']} market)
Product         : {demo['product']}
Subscription    : {demo['subscription_type']}
Tenure          : {demo['tenure_months']} months

=== CHURN INTELLIGENCE ===
Churn Probability    : {churn['churn_probability']*100:.1f}%
Risk Classification  : {churn['churn_risk_label']}
Key Churn Signals    : {', '.join(churn['churn_drivers'])}

=== REVENUE INTELLIGENCE ===
Historical Revenue   : ${rev['total_historical_revenue']:,.2f}
Avg Monthly Revenue  : ${rev['avg_monthly_revenue']:,.2f}
Predicted Next Q Rev : ${rev['predicted_next_quarter_revenue']:,.2f}
Revenue Potential    : {rev['revenue_potential_score']*100:.1f}%
Payment Reliability  : {rev['payment_reliability']*100:.1f}%
Renewal Rate         : {rev['renewal_rate']*100:.1f}%

=== BEHAVIORAL INTELLIGENCE ===
Customer Segment     : {beh['segment_label']}
Engagement Level     : {beh['engagement_level']} (Score: {beh['engagement_score']:.2f})
Avg Monthly Logins   : {beh['avg_login_count']:.0f}
Feature Usage        : {beh['avg_feature_usage']:.0f} features/month
Support Tickets      : {beh['support_tickets']}
Webinar Attendance   : {beh['webinar_attendance']} sessions
Usage Trend          : {'Improving' if beh['usage_trend'] > 0 else 'Declining'} 
                       ({abs(beh['usage_trend']):.3f})

=== COMPOSITE SCORES ===
Customer Value Score : {comp['customer_value_score']*100:.1f}/100
Risk Score           : {comp['risk_score']*100:.1f}/100
Opportunity Score    : {comp['opportunity_score']*100:.1f}/100
Priority Tier        : {comp['priority_tier']}

=== REQUIRED REPORT SECTIONS ===
Generate a complete executive business insight report with these sections:

1. EXECUTIVE SUMMARY (2-3 sentences — key situation at a glance)
2. CHURN RISK ASSESSMENT (Current risk level, key contributing factors, urgency)
3. REVENUE OUTLOOK (Next quarter projection, growth/decline signals, financial risk)
4. CUSTOMER BEHAVIOR ANALYSIS (Engagement patterns, product adoption, support issues)
5. RETENTION STRATEGY (3-5 prioritized, specific actions to prevent churn)
6. UPSELL & CROSS-SELL OPPORTUNITIES (Revenue growth recommendations)
7. PRIORITY ACTION ITEMS (Top 3 immediate actions for the account manager)

Keep the tone professional and strategic. Each section should be specific to 
this customer's data, not generic advice.
"""
    return prompt


# ─────────────────────────────────────────────────────────────────────────────
# LLM Insight Generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_insight_with_api(profile: dict, client) -> str:
    """Call Anthropic API to generate insight."""
    try:
        message = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=1500,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": build_prompt(profile)}
            ]
        )
        return message.content[0].text
    except Exception as e:
        return f"[API Error: {e}] — Falling back to template."


def generate_insight_template(profile: dict) -> str:
    """Template-based insight when API is not available."""

    demo = profile["demographics"]
    churn = profile["churn_intelligence"]
    rev = profile["revenue_intelligence"]
    beh = profile["behavioral_intelligence"]
    comp = profile["composite_scores"]

    risk_lvl = churn["churn_risk_label"]
    churn_pct = churn["churn_probability"] * 100
    seg = beh["segment_label"]
    priority = comp["priority_tier"]

    # Risk-based strategy
    if risk_lvl == "High Risk":
        retention_urgency = "IMMEDIATE intervention required"
        retention_actions = [
            f"Assign a dedicated Customer Success Manager to {profile['customer_id']} within 48 hours",
            "Schedule an executive business review call to understand pain points",
            "Offer a renewal incentive (10-15% discount or feature upgrade)",
            "Provide priority-level technical support to resolve open tickets",
            "Create a customized success plan aligned to their business goals"
        ]
    elif risk_lvl == "Medium Risk":
        retention_urgency = "Proactive engagement recommended within 2 weeks"
        retention_actions = [
            "Schedule a quarterly business review focused on value realization",
            "Share personalized best-practice guides and product tips",
            "Offer a complimentary onboarding refresh session",
            "Monitor usage weekly and trigger alerts for further decline",
            "Introduce the customer to relevant community/forum resources"
        ]
    else:
        retention_urgency = "Standard monitoring — relationship is healthy"
        retention_actions = [
            "Maintain regular check-in cadence (monthly)",
            "Share product roadmap and upcoming features",
            "Identify expansion opportunities within their team",
            "Gather NPS feedback and address any concerns",
            "Reward loyalty with early access to new features"
        ]

    # Upsell based on segment
    if seg == "Champions":
        upsell = ["Premium support tier upgrade", "Enterprise license expansion",
                  "Advanced analytics add-on", "API access package"]
    elif seg == "Growth Potential":
        upsell = ["Upgrade subscription tier", "Additional user seats",
                  "Marketing Cloud integration", "Custom reporting module"]
    else:
        upsell = ["Basic feature upgrade", "Training & certification bundle",
                  "Managed services package"]

    insight = f"""
╔══════════════════════════════════════════════════════════════════════╗
║  CUSTOMER INTELLIGENCE REPORT — {profile['customer_id']:<10}                    ║
║  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}                              ║
╚══════════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. EXECUTIVE SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Customer {profile['customer_id']} is a {demo['tenure_months']}-month {demo['industry']} 
account from {demo['country']} ({demo['market_type']} market) classified as [{seg}] 
with a {churn_pct:.1f}% churn probability and ${rev['predicted_next_quarter_revenue']:,.0f} 
in forecasted next-quarter revenue. Priority: {priority}.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
2. CHURN RISK ASSESSMENT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Risk Level    : {risk_lvl} ({churn_pct:.1f}% probability)
Urgency       : {retention_urgency}
Risk Score    : {comp['risk_score']*100:.1f}/100

Contributing Factors:
""" + "\n".join(f"  • {d}" for d in churn["churn_drivers"]) + f"""

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
3. REVENUE OUTLOOK
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Historical Revenue (Total)  : ${rev['total_historical_revenue']:>10,.2f}
Average Monthly Revenue     : ${rev['avg_monthly_revenue']:>10,.2f}
Predicted Next Quarter      : ${rev['predicted_next_quarter_revenue']:>10,.2f}
Revenue Potential Score     : {rev['revenue_potential_score']*100:.1f}%
Payment Reliability         : {rev['payment_reliability']*100:.1f}%
Renewal Rate                : {rev['renewal_rate']*100:.1f}%

Revenue Drivers:
""" + "\n".join(f"  • {d}" for d in rev["revenue_drivers"]) + f"""

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
4. CUSTOMER BEHAVIOR ANALYSIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Engagement Level     : {beh['engagement_level']} (Score: {beh['engagement_score']:.2f})
Monthly Logins       : {beh['avg_login_count']:.0f} sessions
Feature Adoption     : {beh['avg_feature_usage']:.0f} features/month
Support Load         : {beh['support_tickets']} tickets
Webinar Attendance   : {beh['webinar_attendance']} sessions
Usage Trend          : {'📈 Improving' if beh['usage_trend'] > 0 else '📉 Declining'}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
5. RETENTION STRATEGY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""" + "\n".join(f"  {i+1}. {a}" for i, a in enumerate(retention_actions)) + f"""

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
6. UPSELL & CROSS-SELL OPPORTUNITIES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Opportunity Score: {comp['opportunity_score']*100:.1f}/100
""" + "\n".join(f"  • {u}" for u in upsell) + f"""

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
7. TOP 3 PRIORITY ACTIONS FOR ACCOUNT MANAGER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  [1] {retention_actions[0]}
  [2] {upsell[0] if upsell else 'Strengthen engagement through personalized content'}
  [3] Monitor usage weekly and report any further decline to CS leadership

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
[END OF REPORT — {profile['customer_id']}]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    return insight


# ─────────────────────────────────────────────────────────────────────────────
# Generate Insights for Sample Customers
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Generating LLM-based insights...")

# Initialize API client if available
client = None
api_key = os.environ.get("ANTHROPIC_API_KEY", "")
if ANTHROPIC_AVAILABLE and api_key:
    client = anthropic.Anthropic(api_key=api_key)
    print("  ✓ Anthropic API client initialized")
else:
    print("  ℹ Running in template mode (set ANTHROPIC_API_KEY for LLM mode)")

# Generate for first 5 profiles
NUM_PROFILES = 5
generated_insights = []

for i, profile in enumerate(profiles[:NUM_PROFILES]):
    print(f"\n  Generating insight {i+1}/{NUM_PROFILES}: {profile['customer_id']}...")

    if client:
        insight_text = generate_insight_with_api(profile, client)
        mode = "LLM"
        time.sleep(1)  # Rate limiting
    else:
        insight_text = generate_insight_template(profile)
        mode = "Template"

    # Save individual insight
    output_path = f"outputs/insights/{profile['customer_id']}_insight.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(insight_text)

    generated_insights.append({
        "customer_id": profile["customer_id"],
        "segment": profile["behavioral_intelligence"]["segment_label"],
        "priority": profile["composite_scores"]["priority_tier"],
        "churn_probability": profile["churn_intelligence"]["churn_probability"],
        "predicted_revenue": profile["revenue_intelligence"]["predicted_next_quarter_revenue"],
        "insight_mode": mode,
        "insight_file": output_path
    })

    print(f"  ✓ Saved: {output_path}")
    # Print preview
    print(f"\n  ── INSIGHT PREVIEW ({'First 600 chars'}) ──")
    print(insight_text[:600] + "...\n")

# Save insight index
insight_index = {
    "generation_date": datetime.now().isoformat(),
    "total_customers_analyzed": len(profiles),
    "insights_generated": len(generated_insights),
    "mode": "LLM" if client else "Template",
    "customers": generated_insights
}
with open("outputs/insights/insight_index.json", "w") as f:
    json.dump(insight_index, f, indent=2)

print(f"\n  ✓ Insight index saved: outputs/insights/insight_index.json")
print(f"\n[PHASE 8 COMPLETE] LLM-Based Insight Generation done.")
print(f"  Generated {len(generated_insights)} executive insight reports")
print(f"  Mode: {'Anthropic API (Claude)' if client else 'Template-based'}")
print(f"  Reports saved in: outputs/insights/")
