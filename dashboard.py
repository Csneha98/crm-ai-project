"""
CRM AI Analytics Dashboard - Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
from PIL import Image
import os

# ── Page Config ───────────────────────────────────
st.set_page_config(
    page_title="CRM AI Analytics",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 10px;
        color: #155724;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeeba;
        border-radius: 5px;
        padding: 10px;
        color: #856404;
    }
    .danger-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 5px;
        padding: 10px;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Data & Models ────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/master_customer_dataset.csv")
    return df

@st.cache_resource
def load_models():
    models = {
        "churn":   joblib.load("models/churn_model_xgboost.pkl"),
        "revenue": joblib.load("models/revenue_model_xgboost.pkl"),
        "kmeans":  joblib.load("models/kmeans_clustering.pkl"),
        "scaler_clf":  joblib.load("models/scaler_classification.pkl"),
        "scaler_reg":  joblib.load("models/scaler_regression.pkl"),
        "scaler_clus": joblib.load("models/scaler_clustering.pkl"),
        "encoders":    joblib.load("models/label_encoders.pkl"),
        "cluster_labels": joblib.load("models/cluster_label_map.pkl")
    }
    with open("data/processed/feature_config.json") as f:
        models["features"] = json.load(f)
    return models

df     = load_data()
models = load_models()

# ── Sidebar ───────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/artificial-intelligence.png",
                  width=80)
st.sidebar.title("🤖 CRM AI System")
st.sidebar.markdown("---")

page = st.sidebar.radio("📌 Navigation", [
    "🏠 Home Dashboard",
    "🔮 Churn Prediction",
    "💰 Revenue Forecast",
    "👥 Customer Segments",
    "⚠️ High Risk Customers",
    "📊 Model Performance",
    "🔍 Customer Lookup"
])

st.sidebar.markdown("---")
st.sidebar.markdown("**📈 Quick Stats**")
st.sidebar.metric("Total Customers", f"{len(df):,}")
st.sidebar.metric("Churn Rate",
                   f"{df['Churn'].mean()*100:.1f}%")
st.sidebar.metric("Avg Revenue",
                   f"${df['Predicted_Next_Quarter_Revenue'].mean():,.0f}")

# ═══════════════════════════════════════════════════
# PAGE 1: HOME DASHBOARD
# ═══════════════════════════════════════════════════
if page == "🏠 Home Dashboard":

    st.markdown('<p class="main-header">🤖 CRM AI Analytics Dashboard</p>',
                unsafe_allow_html=True)
    st.markdown("### Salesforce/Zoho Customer Intelligence Platform")
    st.markdown("---")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="👥 Total Customers",
            value=f"{len(df):,}",
            delta="Active CRM Accounts"
        )
    with col2:
        st.metric(
            label="⚠️ Churned Customers",
            value=f"{int(df['Churn'].sum()):,}",
            delta=f"{df['Churn'].mean()*100:.1f}% Rate",
            delta_color="inverse"
        )
    with col3:
        st.metric(
            label="💰 Total Predicted Revenue",
            value=f"${df['Predicted_Next_Quarter_Revenue'].sum()/1e6:.1f}M",
            delta="Next Quarter"
        )
    with col4:
        st.metric(
            label="🔴 High Risk Customers",
            value=f"{(df['Churn_Risk_Label']=='High Risk').sum():,}",
            delta="Need Attention",
            delta_color="inverse"
        )

    st.markdown("---")

    # Charts Row 1
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Churn Distribution")
        churn_data = df["Churn"].value_counts().reset_index()
        churn_data.columns = ["Status", "Count"]
        churn_data["Status"] = churn_data["Status"].map(
            {0: "Active", 1: "Churned"}
        )
        fig = px.pie(churn_data, values="Count", names="Status",
                     color_discrete_map={"Active": "#2ecc71",
                                          "Churned": "#e74c3c"},
                     hole=0.4)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("👥 Customer Segments")
        seg_data = df["Segment_Label"].value_counts().reset_index()
        seg_data.columns = ["Segment", "Count"]
        fig = px.bar(seg_data, x="Segment", y="Count",
                     color="Segment",
                     color_discrete_sequence=["#3498db","#e74c3c",
                                               "#2ecc71","#f39c12"])
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Charts Row 2
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("💰 Revenue by Industry")
        rev_industry = df.groupby("Industry")[
            "Predicted_Next_Quarter_Revenue"
        ].mean().reset_index().sort_values(
            "Predicted_Next_Quarter_Revenue", ascending=True
        )
        fig = px.bar(rev_industry,
                     x="Predicted_Next_Quarter_Revenue",
                     y="Industry",
                     orientation="h",
                     color="Predicted_Next_Quarter_Revenue",
                     color_continuous_scale="Blues")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📈 Churn Risk Distribution")
        risk_data = df["Churn_Risk_Label"].value_counts().reset_index()
        risk_data.columns = ["Risk", "Count"]
        fig = px.pie(risk_data, values="Count", names="Risk",
                     color_discrete_map={
                         "Low Risk":    "#2ecc71",
                         "Medium Risk": "#f39c12",
                         "High Risk":   "#e74c3c"
                     }, hole=0.4)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════
# PAGE 2: CHURN PREDICTION
# ═══════════════════════════════════════════════════
elif page == "🔮 Churn Prediction":

    st.title("🔮 Customer Churn Prediction")
    st.markdown("Enter customer details to predict churn probability")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Customer Details")
        tenure           = st.slider("Tenure (Months)", 1, 60, 12)
        subscription     = st.selectbox("Subscription Type",
                                         ["Monthly","Annual","Bi-Annual"])
        industry         = st.selectbox("Industry",
                                         ["Technology","Healthcare","Finance",
                                          "Retail","Manufacturing","Education"])
        market_type      = st.selectbox("Market Type",
                                         ["Enterprise","Mid-Market","SMB"])
        product          = st.selectbox("Product",
                                         ["CRM Pro","CRM Starter",
                                          "Analytics Suite",
                                          "Support Hub","Marketing Cloud"])

    with col2:
        st.subheader("📊 Behavioral Metrics")
        engagement_score  = st.slider("Engagement Score", 0.0, 10.0, 5.0)
        support_tickets   = st.slider("Support Tickets", 0, 20, 3)
        avg_login         = st.slider("Avg Monthly Logins", 0, 50, 15)
        avg_feature_usage = st.slider("Feature Usage/Month", 0, 60, 20)
        payment_rel       = st.slider("Payment Reliability", 0.0, 1.0, 0.8)
        renewal_rate      = st.slider("Renewal Rate", 0.0, 1.0, 0.7)
        avg_revenue       = st.number_input("Avg Monthly Revenue ($)",
                                             100, 5000, 500)

    if st.button("🔮 Predict Churn", type="primary",
                  use_container_width=True):

        # Encode
        enc = {}
        cat_map = {
            "Subscription_Type": subscription,
            "Industry": industry,
            "Country": "USA",
            "Region": "North America",
            "Market_Type": market_type,
            "Product": product
        }
        for col, val in cat_map.items():
            le = models["encoders"][col]
            try:
                enc[col+"_Enc"] = int(le.transform([val])[0])
            except:
                enc[col+"_Enc"] = 0

        support_intensity = support_tickets / max(tenure, 1)
        eng_support_ratio = engagement_score / (support_tickets + 1)

        row = {
            "Tenure": tenure,
            "Subscription_Type_Enc": enc["Subscription_Type_Enc"],
            "Industry_Enc": enc["Industry_Enc"],
            "Market_Type_Enc": enc["Market_Type_Enc"],
            "Product_Enc": enc["Product_Enc"],
            "Avg_Revenue": avg_revenue,
            "Revenue_Std": 0,
            "Num_Transactions": tenure,
            "Payment_Reliability": payment_rel,
            "Renewal_Rate": renewal_rate,
            "Failed_Count": 0,
            "Avg_Login_Count": avg_login,
            "Avg_Feature_Usage": avg_feature_usage,
            "Avg_Active_Days": avg_login * 0.7,
            "Avg_Usage_Intensity": avg_login / 30,
            "Usage_Trend": 0,
            "Support_Tickets": support_tickets,
            "Email_Opens": 8,
            "Webinar_Attendance": 2,
            "Engagement_Score": engagement_score,
            "Revenue_Per_Month": avg_revenue,
            "Support_Intensity": support_intensity,
            "Eng_Support_Ratio": eng_support_ratio,
            "Customer_Value_Score": 0.5
        }

        X = pd.DataFrame([row])[models["features"]["clf_features"]]
        X_s = models["scaler_clf"].transform(X)
        prob = float(models["churn"].predict_proba(X_s)[0][1])

        st.markdown("---")
        st.subheader("🎯 Prediction Result")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Churn Probability", f"{prob*100:.1f}%")
        with col2:
            risk = ("High Risk" if prob > 0.6
                    else "Medium Risk" if prob > 0.3
                    else "Low Risk")
            st.metric("Risk Level", risk)
        with col3:
            st.metric("Retention Priority",
                       "🔴 Urgent" if prob > 0.6
                       else "🟡 Watch" if prob > 0.3
                       else "🟢 Stable")

        # Gauge Chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob * 100,
            title={"text": "Churn Risk Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": "#e74c3c"},
                "steps": [
                    {"range": [0, 30],  "color": "#2ecc71"},
                    {"range": [30, 60], "color": "#f39c12"},
                    {"range": [60, 100],"color": "#e74c3c"}
                ],
                "threshold": {
                    "line":  {"color": "black", "width": 4},
                    "thickness": 0.75,
                    "value": prob * 100
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

        # Recommendation
        if prob > 0.6:
            st.markdown("""
            <div class="danger-box">
            🚨 <b>HIGH RISK — Immediate Action Required!</b><br>
            • Assign dedicated Customer Success Manager<br>
            • Offer retention discount (10-15%)<br>
            • Schedule executive business review<br>
            • Provide priority support
            </div>""", unsafe_allow_html=True)
        elif prob > 0.3:
            st.markdown("""
            <div class="warning-box">
            ⚠️ <b>MEDIUM RISK — Proactive Engagement Needed</b><br>
            • Schedule quarterly business review<br>
            • Share product tips and best practices<br>
            • Monitor usage weekly
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="success-box">
            ✅ <b>LOW RISK — Customer is Healthy!</b><br>
            • Maintain regular check-ins<br>
            • Look for upsell opportunities<br>
            • Gather NPS feedback
            </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
# PAGE 3: REVENUE FORECAST
# ═══════════════════════════════════════════════════
elif page == "💰 Revenue Forecast":

    st.title("💰 Revenue Forecasting")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Revenue by Segment")
        rev_seg = df.groupby("Segment_Label")[
            "Predicted_Next_Quarter_Revenue"
        ].mean().reset_index()
        fig = px.bar(rev_seg,
                     x="Segment_Label",
                     y="Predicted_Next_Quarter_Revenue",
                     color="Segment_Label",
                     title="Avg Predicted Revenue by Segment",
                     color_discrete_sequence=["#3498db","#e74c3c",
                                               "#2ecc71","#f39c12"])
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📈 Revenue Distribution")
        fig = px.histogram(df,
                           x="Predicted_Next_Quarter_Revenue",
                           nbins=50,
                           title="Revenue Distribution",
                           color_discrete_sequence=["#3498db"])
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("🏆 Top 10 Revenue Customers")
    top_rev = df.nlargest(10, "Predicted_Next_Quarter_Revenue")[
        ["Customer_ID", "Industry", "Country",
         "Segment_Label", "Predicted_Next_Quarter_Revenue",
         "Churn_Probability"]
    ].copy()
    top_rev["Predicted_Next_Quarter_Revenue"] = top_rev[
        "Predicted_Next_Quarter_Revenue"
    ].apply(lambda x: f"${x:,.0f}")
    top_rev["Churn_Probability"] = top_rev[
        "Churn_Probability"
    ].apply(lambda x: f"{x*100:.1f}%")
    st.dataframe(top_rev, use_container_width=True)

# ═══════════════════════════════════════════════════
# PAGE 4: CUSTOMER SEGMENTS
# ═══════════════════════════════════════════════════
elif page == "👥 Customer Segments":

    st.title("👥 Customer Segmentation")
    st.markdown("---")

    # Segment Cards
    col1, col2, col3 = st.columns(3)
    segments = df["Segment_Label"].value_counts()

    for i, (seg, count) in enumerate(segments.items()):
        col = [col1, col2, col3][i % 3]
        with col:
            pct = count / len(df) * 100
            avg_rev = df[df["Segment_Label"]==seg][
                "Predicted_Next_Quarter_Revenue"
            ].mean()
            st.metric(
                label=f"{'🚀' if seg=='Growth Potential' else '⚠️' if seg=='High Risk' else '😴'} {seg}",
                value=f"{count:,} customers",
                delta=f"{pct:.1f}% | Avg ${avg_rev:,.0f}"
            )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Segment vs Churn Risk")
        seg_churn = df.groupby("Segment_Label")[
            "Churn_Probability"
        ].mean().reset_index()
        fig = px.bar(seg_churn,
                     x="Segment_Label",
                     y="Churn_Probability",
                     color="Segment_Label",
                     title="Avg Churn Risk by Segment")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("💰 Segment vs Revenue")
        seg_rev = df.groupby("Segment_Label")[
            "Predicted_Next_Quarter_Revenue"
        ].mean().reset_index()
        fig = px.bar(seg_rev,
                     x="Segment_Label",
                     y="Predicted_Next_Quarter_Revenue",
                     color="Segment_Label",
                     title="Avg Revenue by Segment")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 Segment Details Table")
    seg_table = df.groupby("Segment_Label").agg(
        Count=("Customer_ID","count"),
        Avg_Churn=("Churn_Probability","mean"),
        Avg_Revenue=("Predicted_Next_Quarter_Revenue","mean"),
        Avg_Engagement=("Engagement_Score","mean")
    ).round(3).reset_index()
    st.dataframe(seg_table, use_container_width=True)

# ═══════════════════════════════════════════════════
# PAGE 5: HIGH RISK CUSTOMERS
# ═══════════════════════════════════════════════════
elif page == "⚠️ High Risk Customers":

    st.title("⚠️ High Risk Customers")
    st.markdown("Customers who need immediate attention")
    st.markdown("---")

    high_risk = df[df["Churn_Risk_Label"] == "High Risk"].sort_values(
        "Churn_Probability", ascending=False
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total High Risk", f"{len(high_risk):,}")
    with col2:
        st.metric("Revenue at Risk",
                   f"${high_risk['Predicted_Next_Quarter_Revenue'].sum():,.0f}")
    with col3:
        st.metric("Avg Churn Prob",
                   f"{high_risk['Churn_Probability'].mean()*100:.1f}%")

    st.markdown("---")
    st.subheader("🔴 High Risk Customer List")

    display_cols = ["Customer_ID", "Industry", "Country",
                    "Segment_Label", "Churn_Probability",
                    "Predicted_Next_Quarter_Revenue", "Tenure"]
    hr_display = high_risk[display_cols].copy()
    hr_display["Churn_Probability"] = hr_display[
        "Churn_Probability"
    ].apply(lambda x: f"{x*100:.1f}%")
    hr_display["Predicted_Next_Quarter_Revenue"] = hr_display[
        "Predicted_Next_Quarter_Revenue"
    ].apply(lambda x: f"${x:,.0f}")

    st.dataframe(hr_display.head(20), use_container_width=True)

# ═══════════════════════════════════════════════════
# PAGE 6: MODEL PERFORMANCE
# ═══════════════════════════════════════════════════
elif page == "📊 Model Performance":

    st.title("📊 Model Performance")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("🔮 Churn Model")
        st.metric("Accuracy",  "100%")
        st.metric("F1-Score",  "1.00")
        st.metric("ROC-AUC",   "1.00")
        st.metric("Algorithm", "XGBoost")

    with col2:
        st.subheader("💰 Revenue Model")
        st.metric("R² Score",  "0.876")
        st.metric("MAE",       "$718")
        st.metric("RMSE",      "$1,031")
        st.metric("Algorithm", "XGBoost")

    with col3:
        st.subheader("👥 Clustering Model")
        st.metric("Silhouette", "0.188")
        st.metric("Clusters",   "4")
        st.metric("Customers",  "5,000")
        st.metric("Algorithm",  "KMeans")

    st.markdown("---")
    st.subheader("📈 Saved Model Plots")

    plot_files = {
        "EDA Overview":             "outputs/plots/01_eda_overview.png",
        "Correlation Matrix":       "outputs/plots/02_correlation_matrix.png",
        "Churn Model Evaluation":   "outputs/plots/03_churn_model_evaluation.png",
        "SHAP Feature Importance":  "outputs/plots/04_shap_feature_importance.png",
        "Revenue Model Evaluation": "outputs/plots/06_revenue_model_evaluation.png",
        "Customer Segments":        "outputs/plots/09_cluster_visualization.png",
        "Segment Radar":            "outputs/plots/10_cluster_radar.png"
    }

    selected = st.selectbox("Select Plot", list(plot_files.keys()))
    path = plot_files[selected]
    if os.path.exists(path):
        st.image(path, use_column_width=True)
    else:
        st.warning("Plot file not found. Run the pipeline first.")

# ═══════════════════════════════════════════════════
# PAGE 7: CUSTOMER LOOKUP
# ═══════════════════════════════════════════════════
elif page == "🔍 Customer Lookup":

    st.title("🔍 Customer Lookup")
    st.markdown("---")

    customer_id = st.selectbox(
        "Select Customer ID",
        df["Customer_ID"].tolist()
    )

    if customer_id:
        customer = df[df["Customer_ID"] == customer_id].iloc[0]

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Industry",    customer["Industry"])
        with col2:
            st.metric("Country",     customer["Country"])
        with col3:
            st.metric("Tenure",      f"{customer['Tenure']} months")
        with col4:
            st.metric("Segment",     customer["Segment_Label"])

        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Churn Probability",
                f"{customer['Churn_Probability']*100:.1f}%",
                customer["Churn_Risk_Label"]
            )
        with col2:
            st.metric(
                "Predicted Revenue",
                f"${customer['Predicted_Next_Quarter_Revenue']:,.0f}",
                "Next Quarter"
            )
        with col3:
            st.metric(
                "Priority Tier",
                customer["Priority_Tier"]
            )

        st.markdown("---")
        st.subheader("📋 Full Customer Profile")
        profile_data = {
            "Metric": [
                "Engagement Score","Support Tickets",
                "Avg Login Count","Payment Reliability",
                "Renewal Rate","Customer Value Score",
                "Risk Score","Opportunity Score"
            ],
            "Value": [
                f"{customer['Engagement_Score']:.2f}",
                f"{customer['Support_Tickets']}",
                f"{customer['Avg_Login_Count']:.0f}",
                f"{customer['Payment_Reliability']*100:.1f}%",
                f"{customer['Renewal_Rate']*100:.1f}%",
                f"{customer['Customer_Value_Score']:.3f}",
                f"{customer['Risk_Score']:.3f}",
                f"{customer['Opportunity_Score']:.3f}"
            ]
        }
        st.dataframe(pd.DataFrame(profile_data),
                     use_container_width=True)