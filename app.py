import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
from features import CAT_COLS, FEATURE_COLS, add_features

st.set_page_config(page_title="FinTech Churn Predictor", page_icon="🏦", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "churn_model.joblib")


@st.cache_data
def load_json(path):
    return json.loads(Path(path).read_text())


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


if not (ROOT / "models" / "churn_model.joblib").exists():
    st.error("Model not found. Run src/01_data_cleaning.py, 02_eda.py and 03_train_models.py first.")
    st.stop()

model = load_model()
meta = load_json(ROOT / "models" / "metadata.json")
THR, MED = meta["threshold"], meta["medium_threshold"]
defaults, ranges = meta["numeric_defaults"], meta["numeric_ranges"]

st.title("🏦 Savings Account Dormancy & Churn Prediction")
st.caption(f"Model: {meta['best_model']}  ·  decision threshold: {THR}  ·  predicts churn within 90 days")

tab_pred, tab_eda, tab_models, tab_risk = st.tabs(
    ["🔮 Predict", "📊 EDA insights", "🤖 Model comparison", "🚨 Risk report"])

# ---------------- Predict ----------------
with tab_pred:
    st.subheader("Enter customer details")
    with st.form("customer"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", 18, 100, int(defaults["age"]))
            region = st.selectbox("Region", meta["categories"]["region"])
            employment_type = st.selectbox("Employment type", meta["categories"]["employment_type"])
            annual_income = st.number_input("Annual income (₹)", 0, None, int(defaults["annual_income_inr"]), step=10000)
            tenure = st.number_input("Account tenure (months)", 0, None, int(defaults["account_tenure_months"]))
        with c2:
            app_plan = st.selectbox("App plan", meta["categories"]["app_plan"])
            risk_segment = st.selectbox("Risk segment", meta["categories"]["risk_segment"])
            txns = st.number_input("Monthly transactions", 0, None, int(defaults["monthly_transactions"]))
            spend = st.number_input("Monthly spend (₹)", 0, None, int(defaults["monthly_spend_inr"]), step=1000)
            balance = st.number_input("Average balance (₹)", 0, None, int(defaults["average_balance_inr"]), step=1000)
        with c3:
            failed = st.number_input("Failed payments (6 months)", 0, None, int(defaults["failed_payments_6m"]))
            tickets = st.number_input("Support tickets (6 months)", 0, None, int(defaults["support_tickets_6m"]))
            last_login = st.number_input("Days since last login", 0, None, int(defaults["days_since_last_login"]))
            goal = st.radio("Has savings goal?", ["Yes", "No"], horizontal=True)
            auto = st.radio("Auto-save enabled?", ["Yes", "No"], horizontal=True)
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "age": age, "region": region, "employment_type": employment_type,
            "annual_income_inr": annual_income, "account_tenure_months": tenure,
            "app_plan": app_plan, "risk_segment": risk_segment, "monthly_transactions": txns,
            "monthly_spend_inr": spend, "average_balance_inr": balance,
            "failed_payments_6m": failed, "support_tickets_6m": tickets,
            "days_since_last_login": last_login,
            "has_savings_goal": int(goal == "Yes"), "auto_save_enabled": int(auto == "Yes"),
        }])
        prob = float(model.predict_proba(add_features(row)[FEATURE_COLS])[:, 1][0])
        band = "High" if prob >= THR else "Medium" if prob >= MED else "Low"
        colour = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}[band]

        m1, m2, m3 = st.columns(3)
        m1.metric("Churn probability", f"{prob:.1%}")
        m2.metric("Risk category", f"{colour} {band}")
        m3.metric("Prediction", "Likely to churn" if prob >= THR else "Likely to stay")
        st.progress(min(prob, 1.0))

        actions = {
            "High": "Contact within 7 days: personalised offer (cashback / higher interest), "
                    "relationship-manager call, fix any failed-payment or support issues first.",
            "Medium": "Nudge campaign: push notifications, savings-goal reminders, "
                      "invite to enable auto-save, feature tips.",
            "Low": "Maintain engagement: regular newsletters, loyalty rewards, upsell to higher plan.",
        }
        st.info(f"**Recommended action:** {actions[band]}")

        reasons = []
        if last_login > 30:
            reasons.append(f"Has not logged in for {last_login} days")
        if failed + tickets >= 3:
            reasons.append(f"High friction: {failed} failed payments and {tickets} support tickets")
        if auto == "No":
            reasons.append("Auto-save is not enabled")
        if goal == "No":
            reasons.append("No savings goal set")
        if reasons:
            st.write("**Warning signs in this profile:**")
            for r in reasons:
                st.write(f"- {r}")

# ---------------- EDA ----------------
with tab_eda:
    fig_dir = ROOT / "reports" / "figures"
    summary_path = ROOT / "reports" / "eda_summary.json"
    if summary_path.exists():
        s = load_json(summary_path)
        k1, k2 = st.columns(2)
        k1.metric("Customers analysed", f"{s['rows']:,}")
        k2.metric("Overall churn rate", f"{s['churn_rate_pct']}%")
    eda_figs = sorted(p for p in fig_dir.glob("0*.png"))
    if not eda_figs:
        st.warning("Run src/02_eda.py to generate the charts.")
    for i in range(0, len(eda_figs), 2):
        cols = st.columns(2)
        for col, p in zip(cols, eda_figs[i:i + 2]):
            col.image(str(p), caption=p.stem[3:].replace("_", " ").title(), width="stretch")

# ---------------- Models ----------------
with tab_models:
    comp_path = ROOT / "reports" / "model_comparison.csv"
    if comp_path.exists():
        st.subheader("Test-set performance")
        st.dataframe(load_csv(comp_path), width="stretch", hide_index=True)
    figs = ["10_roc_pr_curves.png", "09_threshold_sweep.png",
            "11_confusion_matrix.png", "12_feature_importance.png"]
    cols = st.columns(2)
    for i, name in enumerate(figs):
        p = ROOT / "reports" / "figures" / name
        if p.exists():
            cols[i % 2].image(str(p), width="stretch")

# ---------------- Risk report ----------------
with tab_risk:
    risk_path = ROOT / "data" / "churn_risk_report.csv"
    if risk_path.exists():
        risk = load_csv(risk_path)
        counts = risk["risk_category"].value_counts()
        r1, r2, r3 = st.columns(3)
        r1.metric("🔴 High risk", f"{counts.get('High', 0):,}")
        r2.metric("🟠 Medium risk", f"{counts.get('Medium', 0):,}")
        r3.metric("🟢 Low risk", f"{counts.get('Low', 0):,}")
        band = st.multiselect("Show risk categories", ["High", "Medium", "Low"], default=["High"])
        view = risk[risk["risk_category"].isin(band)]
        st.dataframe(view.head(500), width="stretch", hide_index=True)
        st.download_button("Download full risk report (CSV)", risk.to_csv(index=False),
                           "churn_risk_report.csv", "text/csv")
    else:
        st.warning("Run src/03_train_models.py to create the risk report.")
