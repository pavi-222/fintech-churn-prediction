# FinTech Savings Account Dormancy & Customer Churn Prediction

This project predicts whether a savings-account customer will churn within the next 90 days (`churn_90d`). It uses 100,000 customer records and is a GUVI x HCL capstone.

## Tech stack
Python (Pandas, NumPy), scikit-learn, Matplotlib, MySQL (SQLAlchemy + PyMySQL), Streamlit

## Project structure
```
fintech_churn/
├── data/                   raw.csv (you add this), cleaned.csv, churn_risk_report.csv
├── models/                 churn_model.joblib, metadata.json
├── reports/                cleaning_report.json, eda_summary.json, model_comparison.csv,
│   └── figures/            threshold_sweep.csv, feature_importance.csv + 12 charts
├── src/
│   ├── features.py         shared column lists + feature engineering
│   ├── 01_data_cleaning.py
│   ├── 02_eda.py
│   ├── 03_train_models.py
│   └── 04_load_to_mysql.py
├── app.py                  Streamlit app
└── requirements.txt
```

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

# put the dataset at data/raw.csv, then:
python src/01_data_cleaning.py
python src/02_eda.py
python src/03_train_models.py
python src/04_load_to_mysql.py      # needs MySQL running; set MYSQL_PASSWORD first
streamlit run app.py
```

## Methodology
1. **Cleaning.** Coerce data types, standardise category text, remove exact duplicates and duplicate customer IDs, convert invalid values (age outside 18–100, negative amounts or counts, non-0/1 flags) to missing, then impute medians for numeric columns and modes for categorical ones. IQR outliers are counted for every numeric column. Money columns are capped rather than dropped, because high income and balances are real customers. Count columns are kept as they are, since high values are themselves a churn signal.
2. **EDA.** Overall churn rate, churned vs retained comparison, churn rate by region, plan, segment and engagement flags, login-recency decay, friction (failed payments and tickets), and a correlation heatmap.
3. **Feature engineering.** Four engineered features: `spend_to_income`, `balance_to_spend`, `friction_score` and `inactive_30d`. Numeric columns go through StandardScaler and categorical ones through OneHotEncoder inside a single sklearn Pipeline, so the app transforms inputs exactly like training.
4. **Split.** A stratified 80:20 train/test split, with a stratified validation set carved from the training portion. The test set is used only once, at the end.
5. **Models.** Logistic Regression (baseline), Random Forest and Extra Trees, all with `class_weight="balanced"` for the class imbalance. The best model is chosen by validation PR-AUC.
6. **Evaluation.** Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, the confusion matrix, and ROC/PR curves.
7. **Threshold.** Thresholds are swept on validation, and the one that maximises F2 is chosen. F2 weights recall twice as much as precision, because missing a churner costs more than an unneeded retention offer.
8. **Risk bands.** High means probability is at or above the threshold. Medium means it is at least half the threshold. Low covers the rest. The scores are exported to `data/churn_risk_report.csv` and also loaded into MySQL.
