# Financial Fraud Detection (End-to-End ML & XAI)

An end-to-end Machine Learning and Explainable AI (XAI) application for detecting fraudulent financial transactions (`isFraud`), built with **scikit-learn**, **SHAP**, and **Streamlit**.

## Project Overview

- **Dataset:** PaySim-style synthetic financial transactions (`6,362,620` rows, `0.129%` fraud prevalence).
- **Feature Engineering:** 17 model features including sender/destination balance errors, account drain flags, amount-to-balance ratio, merchant flag, and time features.
- **Model Selection:** Compared Logistic Regression, Decision Tree, and Random Forest using 3-Fold Stratified Cross-Validation on Average Precision (PR-AUC).
- **Winning Model (`Random Forest`):** Evaluated on the full held-out test set (`1,272,524` transactions) — **Precision: `1.0000`**, **Recall: `0.9970`**, **F1-Score: `0.9985`**, **PR-AUC: `0.9976`**, **ROC-AUC: `0.9988`**.
- **Explainable AI:** Global and Local SHAP (`TreeExplainer`) waterfall/summary explanations.

## Repository Structure

- `app.py` — Streamlit web application (Dashboard, Transaction Risk Checker with Local SHAP, Global XAI, History & Alerts, Dataset Chatbot).
- `best_fraud_detection_pipeline(1).joblib` — Complete fitted scikit-learn `Pipeline` (preprocessing + tuned Random Forest).
- `Error analysis done.ipynb` — Complete notebook covering Tasks 1–3, Error Analysis, Reliability/Calibration, and SHAP Explainable AI.
- `requirements.txt` — Python dependencies for local and Streamlit Cloud deployment.
- `.gitignore` — Excludes large raw data files (`financial_txns.csv`, `financial_txns.parquet`) that exceed GitHub's 100 MB limit.

## Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. *(Optional for Dashboard/Global XAI/Chatbot tabs)* Place `financial_txns.csv` in the project root.
3. *(Optional for Chatbot tab)* Add your Gemini API key to `.streamlit/secrets.toml`:
   ```toml
   GEMINI_API_KEY = "your-api-key"
   ```
4. Launch Streamlit:
   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (the `.gitignore` automatically skips the >100 MB dataset files).
2. Go to [share.streamlit.io](https://share.streamlit.io/), connect your GitHub repo, and set the main file path to `app.py`.
3. *(Optional)* Add `GEMINI_API_KEY` under **App Settings → Secrets** if using the Chatbot tab.
4. Click **Deploy**. The **Transaction Risk Checker** and **Local SHAP** features run directly from `best_fraud_detection_pipeline(1).joblib` without needing the 503 MB CSV.
