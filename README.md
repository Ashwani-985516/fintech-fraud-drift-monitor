# FinTech Real-Time Fraud Detection & Data Drift Monitor

Portfolio project for fraud-risk scoring and production-data monitoring. It combines an XGBoost fraud classifier with a Streamlit checkout demo, batch scoring, and Population Stability Index (PSI) monitoring.

- **Author:** [Ashwani Singh](https://ashwanisingh.com/)
- **GitHub:** [Ashwani-985516](https://github.com/Ashwani-985516)
- **Repository:** [fintech-fraud-drift-monitor](https://github.com/Ashwani-985516/fintech-fraud-drift-monitor)
- **Live app:** _Coming soon — deploy this repository to Streamlit Community Cloud._

## Project Overview

The project demonstrates an end-to-end fraud-detection workflow: historical transaction data is collected for model development, transformed into model features, scored by an imbalanced-class XGBoost classifier, and monitored for changes in production data. The deployed Streamlit app loads the saved model and preprocessor locally; it does **not** connect to MySQL at runtime.

## Architecture

```text
MySQL / historical transaction data
                |
                v
FraudPreprocessor (feature preparation and encoding)
                |
                v
XGBoost classifier (scale_pos_weight = 38.04)
                |
                v
Saved model + preprocessor + reference sample
                |
                v
Streamlit app
  1. Live Payment Checkout
  2. Batch CSV Fraud Scan
  3. Data Drift Monitor (PSI)
```

MySQL is an optional data-collection source for offline model development. The Streamlit inference app uses the checked-in model artifacts and reference sample, so no database credentials are required to run or deploy it.

The optional `Data_collection/upload_data.py` collector is not imported by the app and is not included in the lightweight deployment requirements.

The drift monitor compares an uploaded production CSV or simulated drifted sample against `reference_data.csv`. It reports PSI for `TransactionAmt`, `dist1`, `C1`, `C2`, `D1`, and the fraud-probability score, and plots reference/current distributions for the selected feature.

## Key Metrics

- **ROC-AUC:** 0.8969 (approximately 0.90 on the project evaluation split)
- **Imbalance handling:** `scale_pos_weight = 38.04`
- **Locked fraud decision threshold:** 0.60
- **Drift bands:** PSI `< 0.10` healthy; `0.10–<0.25` monitor; `>= 0.25` significant drift

The ROC-AUC is the recorded evaluation result for the model artifact and split used in this project; results may vary when the data or training split changes.

## Run Locally

From the project directory, create a virtual environment and install the pinned app dependencies.

### Windows PowerShell

```powershell
py -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

The app requires these files in the project root:

- `xgboost_fraud_model.pkl`
- `preprocessor.pkl`
- `reference_data.csv`

These are intentionally not excluded by `.gitignore`. Raw Kaggle CSVs and local secrets/virtual environments are excluded.

## Streamlit Community Cloud

1. Push the project to GitHub with the three required artifacts above.
2. In Streamlit Community Cloud, create an app from the repository and select `app.py` as the entry point.
3. No MySQL secrets are required for app inference.
4. Add the deployed URL here:

   **Live app:** _Add your Streamlit Cloud URL_

## Project Files

- `app.py` — Streamlit user interface and inference workflow
- `predictor.py` — model loading and single/batch scoring
- `fraud_preprocessor.py` — reusable feature preparation
- `drift_monitor.py` — PSI calculations, statuses, and drift simulation
- `Data_collection/upload_data.py` — optional MySQL ingestion for offline collection
- `reference_data.csv` — baseline model-feature sample used by the drift monitor
- `requirements.txt` — pinned Streamlit Cloud runtime dependencies
