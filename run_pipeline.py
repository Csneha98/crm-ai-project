"""
=============================================================================
MASTER PIPELINE RUNNER
Enterprise AI-Powered Customer Analytics - Salesforce/Zoho CRM
=============================================================================
Run this script to execute all phases in sequence.
=============================================================================
"""

import subprocess
import sys
import time
from datetime import datetime

PHASES = [
    ("Phase 1 & 2", "01_data_generation_eda.py",  "Data Generation & EDA"),
    ("Phase 3",     "02_preprocessing.py",          "Preprocessing & Feature Engineering"),
    ("Phase 4",     "03_churn_prediction.py",        "Churn Prediction Model"),
    ("Phase 5",     "04_revenue_forecasting.py",     "Revenue Forecasting Model"),
    ("Phase 6",     "05_customer_segmentation.py",   "Customer Segmentation"),
    ("Phase 7",     "06_customer_profiling.py",      "Customer Intelligence Profiling"),
    ("Phase 8",     "07_llm_insights.py",            "LLM Insight Generation"),
]

def run_phase(phase_name, script, description):
    print(f"\n{'='*70}")
    print(f"  RUNNING {phase_name}: {description}")
    print(f"  Script: {script}")
    print(f"{'='*70}")
    start = time.time()
    result = subprocess.run([sys.executable, script], capture_output=False)
    elapsed = time.time() - start
    status = "✓ SUCCESS" if result.returncode == 0 else "✗ FAILED"
    print(f"\n  {status} — {phase_name} completed in {elapsed:.1f}s")
    return result.returncode == 0, elapsed

def main():
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║   ENTERPRISE AI — CRM CUSTOMER ANALYTICS SYSTEM                     ║")
    print("║   Salesforce/Zoho Intelligence Platform                              ║")
    print(f"║   Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}                                   ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")

    results = []
    total_start = time.time()

    for phase_name, script, description in PHASES:
        success, elapsed = run_phase(phase_name, script, description)
        results.append((phase_name, description, success, elapsed))
        if not success:
            print(f"\n  ⚠ Pipeline halted at {phase_name}. Fix errors and retry.")
            break

    total_time = time.time() - total_start

    print(f"\n{'='*70}")
    print("  PIPELINE EXECUTION SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Phase':<15} {'Description':<40} {'Status':<10} {'Time':>6}")
    print(f"  {'-'*75}")
    for phase_name, description, success, elapsed in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {phase_name:<15} {description:<40} {status:<10} {elapsed:>5.1f}s")

    all_passed = all(r[2] for r in results)
    print(f"\n  Total Time: {total_time:.1f}s")
    print(f"  Status    : {'ALL PHASES COMPLETE ✓' if all_passed else 'PIPELINE INCOMPLETE ✗'}")

    if all_passed:
        print("""
╔══════════════════════════════════════════════════════════════════════╗
║  OUTPUT ARTIFACTS                                                    ║
║                                                                      ║
║  data/processed/master_customer_dataset.csv   — Full dataset         ║
║  models/churn_model_xgboost.pkl               — Churn model          ║
║  models/revenue_model_xgboost.pkl             — Revenue model        ║
║  models/kmeans_clustering.pkl                 — Clustering model     ║
║  outputs/plots/                               — All visualizations   ║
║  outputs/profiles/all_customer_profiles.json  — Intelligence profiles║
║  outputs/insights/                            — Executive reports    ║
║  outputs/reports/executive_summary.csv        — KPI summary          ║
╚══════════════════════════════════════════════════════════════════════╝
""")

if __name__ == "__main__":
    main()
