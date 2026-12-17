<h1 align="center">🏦 FinTech Savings Account Dormancy &<br>Customer Churn Prediction</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/MySQL-Database-4479A1?logo=mysql&logoColor=white" alt="MySQL" />
  <img src="https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white" alt="Pandas" />
</p>

<p align="center">
An end-to-end machine learning project that predicts which savings-account customers are likely to <b>churn within the next 90 days</b>, so a FinTech business can act before they leave.<br>
<i>GUVI × HCL capstone · Data Science / AI-ML track</i>
</p>

<p align="center">
  <img src="docs/images/pipeline_overview.png" width="100%" alt="Project pipeline" />
</p>

---

## 📑 Table of contents

1. [Business problem](#-business-problem)
2. [Dataset](#-dataset)
3. [Results at a glance](#-results-at-a-glance)
4. [Exploratory data analysis](#-exploratory-data-analysis)
5. [Model evaluation](#-model-evaluation)
6. [Streamlit app](#-streamlit-app)
7. [Key findings and recommendations](#-key-findings-and-retention-recommendations)
8. [Methodology](#-methodology)
9. [Project structure](#-project-structure)
10. [How to run](#-how-to-run)
11. [Limitations and future work](#-limitations-and-future-work)
12. [Author](#-author)

---

## 📌 Business problem

Digital banks usually notice a customer has left only after the account goes quiet, which is too late for a retention offer. This project scores every customer with a **churn probability** and sorts them into **High / Medium / Low** risk, so the retention team can spend its budget where it matters most.

**Objectives**
- Identify customers at high risk of becoming inactive
- Understand which factors drive churn
- Support targeted retention campaigns
- Provide insights through EDA, visualisations and an interactive app

## 📊 Dataset

| Item | Detail |
|---|---|
| Records | **100,000** customers |
| Target | `churn_90d` (1 = churned within 90 days, 0 = retained) |
| Class balance | **5%** churn (5,000 churned vs 95,000 retained), heavily imbalanced |
| Domain | FinTech, banking and customer analytics |

<details>
<summary><b>Feature dictionary (17 columns)</b></summary>

| Feature | Description |
|---|---|
| `customer_id` | Unique customer identifier |
| `age` | Age in years |
| `region` | Geographic region (e.g. Metro, Tier 1, Tier 2, Rural) |
| `employment_type` | Employment category (e.g. Salaried, Self-employed, Student, Gig/Contract) |
| `annual_income_inr` | Estimated annual income in ₹ |
| `account_tenure_months` | Months the customer has held the savings account |
| `app_plan` | Subscription plan (Basic, Plus, Premium) |
| `risk_segment` | Risk category assigned to the customer (Low, Medium, High) |
| `monthly_transactions` | Number of transactions per month |
| `monthly_spend_inr` | Monthly spending in ₹ |
| `average_balance_inr` | Average account balance in ₹ |
| `failed_payments_6m` | Failed payment attempts in the last 6 months |
| `support_tickets_6m` | Support tickets raised in the last 6 months |
| `days_since_last_login` | Days since the most recent app login |
| `has_savings_goal` | 1 if a savings goal is set, else 0 |
| `auto_save_enabled` | 1 if auto-save is enabled, else 0 |
| `churn_90d` | **Target**: 1 = churned within 90 days |

</details>

> The raw dataset is not stored in this repository. See [How to run](#-how-to-run).

---

## 🏆 Results at a glance

All numbers below come from a **held-out test set of 20,000 customers**, used only once at the end.

| Metric | Value |
|---|---|
| Final model | Extra Trees, decision threshold **0.52** |
| ROC-AUC | **0.723** |
| PR-AUC | **0.182** (about 3.5× better than random guessing at 0.05) |
| Recall at threshold | **0.44** (catches 44% of real churners) |
| Precision at threshold | **0.13** |
| High-risk churn rate | **13.2%** against 1.8% for Low risk (about **7×** higher) |

<p align="center">
  <img src="docs/images/risk_bands.png" width="60%" alt="Churn rate by risk band" />
</p>

The High band is only about 17% of customers but captures roughly **44% of all churners**, so a retention campaign aimed at it is much more efficient than contacting customers at random (5% hit rate).

---

## 🔎 Exploratory data analysis

<p align="center">
  <img src="reports/figures/01_churn_distribution.png" width="40%" alt="Churn distribution" />
  <img src="reports/figures/05_churn_by_login_recency.png" width="52%" alt="Churn by login recency" />
</p>

<p align="center">
  <img src="reports/figures/03_churn_by_category.png" width="48%" alt="Churn by category" />
  <img src="reports/figures/06_churn_by_friction.png" width="48%" alt="Churn by friction" />
</p>

<p align="center">
  <img src="reports/figures/02_numeric_vs_churn.png" width="48%" alt="Numeric features retained vs churned" />
  <img src="reports/figures/07_correlation_heatmap.png" width="48%" alt="Correlation heatmap" />
</p>

---

## 📈 Model evaluation

Three models were trained on the same preprocessing pipeline, with `class_weight="balanced"` to handle the 5% minority class, and compared on a validation set before the single final test evaluation.

<p align="center">
  <img src="docs/images/model_comparison.png" width="100%" alt="Model comparison" />
</p>

| Model (test, threshold 0.5) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7015 | 0.1027 | 0.6420 | 0.1770 | 0.7392 | 0.1777 |
| Random Forest | 0.8130 | 0.1317 | 0.4900 | 0.2076 | 0.7260 | 0.1811 |
| Extra Trees | 0.8040 | 0.1239 | 0.4810 | 0.1971 | 0.7229 | 0.1817 |
| **Extra Trees, tuned (threshold 0.52)** | **0.8274** | **0.1320** | **0.4400** | **0.2031** | **0.7229** | **0.1817** |

**How to read this.** The three models score almost the same, so the final pick came from validation PR-AUC (the metric that focuses on the minority churn class) and the threshold from business logic, not from a big performance gap.

### Threshold optimisation

The threshold was chosen on **validation data**, before touching the test set. Maximising **F2** (recall weighted twice as much as precision) gave **0.52**, because missing a churner costs more than sending one unnecessary retention offer.

<p align="center">
  <img src="reports/figures/09_threshold_sweep.png" width="48%" alt="Threshold sweep" />
  <img src="reports/figures/11_confusion_matrix.png" width="36%" alt="Confusion matrix" />
</p>

<p align="center">
  <img src="reports/figures/10_roc_pr_curves.png" width="60%" alt="ROC and PR curves" />
</p>

### Feature importance

<p align="center">
  <img src="reports/figures/12_feature_importance.png" width="55%" alt="Feature importance" />
</p>

---

## 🖥️ Streamlit app

The interactive app has four tabs:

| Tab | What it does |
|---|---|
| 🔮 **Predict** | Enter a customer's details to get the churn probability, risk category, recommended retention action and the warning signs in that profile |
| 📊 **EDA insights** | Browse the EDA charts and headline metrics |
| 🤖 **Model comparison** | Test-set metrics, ROC/PR curves, threshold sweep, confusion matrix, feature importance |
| 🚨 **Risk report** | Filter customers by risk band and download the full risk report as CSV |

<!--
ADD YOUR APP SCREENSHOTS HERE
1. Save screenshots in docs/screenshots/ as app_predict.png, app_eda.png, app_models.png, app_risk.png
2. Delete the two comment marker lines (the first and last lines of this block) so the tables below show up

| Predict | EDA insights |
|---|---|
| ![Predict](docs/screenshots/app_predict.png) | ![EDA](docs/screenshots/app_eda.png) |

| Model comparison | Risk report |
|---|---|
| ![Models](docs/screenshots/app_models.png) | ![Risk](docs/screenshots/app_risk.png) |
-->

---

## 💡 Key findings and retention recommendations

**What drives churn**
- **Friction is the strongest signal.** Failed payments (correlation about 0.16) and support tickets (about 0.12) are linked to higher churn, and the combined `friction_score` feature is the strongest at about 0.18.
- **Newer customers leave more.** Longer account tenure goes with lower churn (correlation about -0.10).
- **Engagement features help a little.** Auto-save and more monthly transactions are linked to slightly lower churn.
- **Income, age and balance are weak signals.** Their distributions barely differ between churned and retained customers.
- **Each signal is weak on its own,** so overall scores are moderate. Use the model to **rank customers by risk**, not to be certain about any one person.

**Suggested actions by risk level**

| Risk level | Suggested action |
|---|---|
| 🔴 **High** | Contact quickly with a personalised offer, fix open payment or support issues first, consider a relationship-manager call |
| 🟠 **Medium** | Low-cost nudges: push notifications, savings-goal reminders, invite to switch on auto-save |
| 🟢 **Low** | Keep on normal communication and loyalty rewards; no extra retention spend needed |

---

## 🧠 Methodology

1. **Data cleaning.** Type coercion, category text standardisation, duplicate removal, invalid values (age outside 18-100, negative amounts, non 0/1 flags) set to missing, then median / mode imputation. IQR outliers were counted for every numeric column. Money columns were **capped** rather than dropped, because high income and balances are real customers, and count columns were kept because high values are themselves a churn signal.
2. **EDA.** Overall churn rate, retained vs churned comparisons, churn by region / plan / segment, login-recency decay, friction analysis and a correlation heatmap.
3. **Feature engineering.** Four engineered features: `spend_to_income`, `balance_to_spend`, `friction_score`, `inactive_30d`. Scaling (StandardScaler) and one-hot encoding sit inside an sklearn `Pipeline`, so the app transforms inputs exactly as training did.
4. **Split.** Stratified 80:20 train/test, with a stratified validation set taken from the training portion. The test set is touched once.
5. **Models.** Logistic Regression (baseline), Random Forest, Extra Trees, all with balanced class weights. Best model chosen by validation PR-AUC.
6. **Threshold tuning.** Sweep from 0.05 to 0.95 on validation, maximising F2. Chosen threshold: **0.52**.
7. **Risk bands.** High = probability at or above the threshold, Medium = at least half the threshold, Low = the rest.
8. **Storage and deployment.** Cleaned data and the risk report are loaded into MySQL, and the trained pipeline is served through Streamlit.

---

## 🗂️ Project structure

```
fintech-churn-prediction/
├── app.py                      # Streamlit app
├── requirements.txt
├── .streamlit/config.toml      # app theme (optional)
├── data/                       # raw.csv (you add this), cleaned.csv, churn_risk_report.csv
├── models/                     # churn_model.joblib, metadata.json
├── reports/                    # metric CSVs, JSON summaries
│   └── figures/                # EDA and evaluation charts
├── docs/
│   ├── images/                 # README graphics
│   └── screenshots/            # app screenshots
└── src/
    ├── features.py             # shared columns + feature engineering
    ├── 01_data_cleaning.py
    ├── 02_eda.py
    ├── 03_train_models.py
    └── 04_load_to_mysql.py
```

---

## 🚀 How to run

```bash
# 1. Clone and enter the project
git clone https://github.com/pavi-222/fintech-churn-prediction.git
cd fintech-churn-prediction

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset as data/raw.csv, then run the pipeline in order
python src/01_data_cleaning.py
python src/02_eda.py
python src/03_train_models.py

# 5. (Optional) store the cleaned data in MySQL
export MYSQL_PASSWORD="your-password"      # Windows PowerShell: $env:MYSQL_PASSWORD="your-password"
python src/04_load_to_mysql.py

# 6. Launch the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

**Tech stack:** Python, Pandas, NumPy, scikit-learn, Matplotlib, SQLAlchemy, PyMySQL, MySQL, Streamlit.

---

## ⚠️ Limitations and future work

- The dataset has a weak signal and only 5% churners, so precision is low (about 13% at the chosen threshold). The model is a prioritisation tool, not a certainty.
- The exported risk report scores all customers, including ones the model trained on, so quote the **test-set** numbers above for honest performance.
- Next steps: gradient boosting (XGBoost / LightGBM), probability calibration, SHAP explanations for individual customers, a cost-based threshold using real offer cost and customer lifetime value, and cloud deployment of the app.

---

## 👩‍💻 Author

**Pavithira S.**, B.Tech Computer Science Engineering, Kalasalingam University
GitHub: [@pavi-222](https://github.com/pavi-222)
