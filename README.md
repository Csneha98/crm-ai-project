# Enterprise AI-Powered Customer Analytics System
### Salesforce/Zoho CRM Intelligence Platform

A complete end-to-end enterprise AI system that predicts churn, forecasts revenue, segments customers, and generates executive insights using LLMs.

---

## 📁 Project Structure

```
crm_ai_project/
│
├── 01_data_generation_eda.py      # Phase 1 & 2: Data generation + EDA
├── 02_preprocessing.py            # Phase 3: Preprocessing & feature engineering
├── 03_churn_prediction.py         # Phase 4: Churn model (XGBoost + SHAP)
├── 04_revenue_forecasting.py      # Phase 5: Revenue forecasting model
├── 05_customer_segmentation.py    # Phase 6: KMeans clustering
├── 06_customer_profiling.py       # Phase 7: Intelligence fusion & profiling
├── 07_llm_insights.py             # Phase 8: LLM-based insight generation
├── run_pipeline.py                # Master pipeline runner
├── requirements.txt               # Python dependencies
│
├── data/
│   ├── raw/                       # Generated CSV files
│   └── processed/                 # Preprocessed & merged datasets
│
├── models/                        # Serialized model files (.pkl)
│
└── outputs/
    ├── plots/                     # All visualizations (PNG)
    ├── profiles/                  # Customer JSON intelligence profiles
    ├── insights/                  # Executive insight reports (TXT)
    └── reports/                   # Summary CSV reports
```

---

## ⚙️ Setup & Installation

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate          # Linux/Mac
venv\Scripts\activate             # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Set Anthropic API key for LLM insights
```bash
export ANTHROPIC_API_KEY="your-api-key-here"   # Linux/Mac
set ANTHROPIC_API_KEY=your-api-key-here         # Windows
```

---

## 🚀 Running the Project

### Run all phases at once:
```bash
python run_pipeline.py
```

### Run individual phases:
```bash
python 01_data_generation_eda.py      # Generate data + EDA
python 02_preprocessing.py             # Preprocess
python 03_churn_prediction.py          # Train churn model
python 04_revenue_forecasting.py       # Train revenue model
python 05_customer_segmentation.py     # Cluster customers
python 06_customer_profiling.py        # Build profiles
python 07_llm_insights.py              # Generate insights
```

---

## 📊 ML Models Used

| Task | Algorithm | Key Metric |
|------|-----------|------------|
| Churn Prediction | XGBoost + GradientBoosting | ROC-AUC, F1-Score |
| Revenue Forecast | XGBoost Regressor | R², RMSE, MAE |
| Segmentation | KMeans (K=4) | Silhouette Score |
| Imbalance Handling | SMOTE | Class distribution |
| Explainability | SHAP TreeExplainer | Feature importance |

---

## 📂 Output Files

| File | Description |
|------|-------------|
| `data/processed/master_customer_dataset.csv` | Full dataset with all predictions |
| `models/churn_model_xgboost.pkl` | Trained churn classifier |
| `models/revenue_model_xgboost.pkl` | Trained revenue regressor |
| `models/kmeans_clustering.pkl` | Trained clustering model |
| `outputs/plots/*.png` | All EDA & model evaluation plots |
| `outputs/profiles/all_customer_profiles.json` | 5000 customer JSON profiles |
| `outputs/insights/*.txt` | Executive insight reports |
| `outputs/reports/executive_summary.csv` | KPI summary table |

---

## 🏷️ Customer Segments

| Segment | Description |
|---------|-------------|
| Champions | High engagement, low churn risk, high value |
| Growth Potential | Mid-engagement, high revenue potential |
| High Risk | Low engagement, high churn probability |
| Dormant | Low engagement, low revenue contribution |

---

## 🔑 Key Features Engineered

- `Payment_Reliability` — % of transactions paid on time
- `Revenue_Per_Month` — Monthly revenue normalized by tenure
- `Engagement_Level` — Derived from engagement score thresholds
- `Usage_Trend` — Change in usage intensity over time
- `Customer_Value_Score` — Composite score (revenue + engagement + renewal)
- `Risk_Score` — Composite churn risk (churn prob + support + renewal)
- `Opportunity_Score` — Revenue growth potential score

---

## 🛠 Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `SHAP` · `imbalanced-learn` · `Matplotlib` · `Seaborn` · `Anthropic Claude API` · `Joblib`

---

## 📝 Notes

- The dataset is **synthetically generated** to simulate real Salesforce/Zoho CRM data
- Run phases **in order** — each phase depends on outputs from the previous
- LLM insights work in **template mode** without an API key, or **full Claude mode** with one
- All models are **serialized** with joblib for deployment readiness

---

## 👤 Author

Enterprise AI Project — CRM Customer Analytics System  
*Simulating real-world Salesforce/Zoho AI implementation*
