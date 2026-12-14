"""Step 3 - Feature engineering, model training, evaluation, threshold tuning, risk report.

Run:    python src/03_train_models.py
Output: models/churn_model.joblib, models/metadata.json,
        reports/model_comparison.csv, reports/threshold_sweep.csv,
        reports/feature_importance.csv, reports/figures/*, data/churn_risk_report.csv
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, fbeta_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.append(str(Path(__file__).parent))
from features import (BIN_COLS, CAT_COLS, FEATURE_COLS, ID_COL, MODEL_NUM_COLS, NUM_COLS,
                      TARGET, add_features)

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)
SEED = 42

# ---------- 1. Features and target ----------
df = add_features(pd.read_csv(ROOT / "data" / "cleaned.csv"))
X, y = df[FEATURE_COLS], df[TARGET]
print(f"Class balance: {y.value_counts().to_dict()}  (churn rate {100 * y.mean():.2f}%)")

# ---------- 2. Split: 80:20 train/test, then validation out of the training part ----------
# The test set is used ONCE at the very end. The threshold is chosen on validation.
X_trval, X_test, y_trval, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_trval, y_trval, test_size=0.20,
                                                  stratify=y_trval, random_state=SEED)
print(f"Train {len(X_train):,} | Validation {len(X_val):,} | Test {len(X_test):,}")

# ---------- 3. Preprocessing pipeline ----------
preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), MODEL_NUM_COLS),
    ("bin", SimpleImputer(strategy="most_frequent"), BIN_COLS),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
])

# class_weight="balanced" makes every model pay more attention to the minority churn class
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=20,
                                            class_weight="balanced", n_jobs=-1, random_state=SEED),
    "Extra Trees": ExtraTreesClassifier(n_estimators=300, max_depth=16, min_samples_leaf=20,
                                        class_weight="balanced", n_jobs=-1, random_state=SEED),
}


def metrics(y_true, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
    }


# ---------- 4. Train and compare on validation ----------
fitted, val_rows = {}, []
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", clf)])
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    m = metrics(y_val, pipe.predict_proba(X_val)[:, 1])
    val_rows.append({"model": name, **m})
    print(f"[validation] {name:20s} PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} "
          f"Recall={m['recall']:.3f} Precision={m['precision']:.3f}")

val_df = pd.DataFrame(val_rows)
# PR-AUC is the selection metric: it focuses on the minority churn class
best_name = val_df.sort_values("pr_auc", ascending=False).iloc[0]["model"]
best = fitted[best_name]
print(f"\nBest model on validation PR-AUC: {best_name}")

# ---------- 5. Threshold optimisation on validation ----------
# Business view: missing a churner (lost customer) costs more than a wasted retention
# offer, so we maximise F2 (recall weighted twice as much as precision).
val_prob = best.predict_proba(X_val)[:, 1]
sweep = []
for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
    pred = (val_prob >= t).astype(int)
    sweep.append({"threshold": t,
                  "precision": precision_score(y_val, pred, zero_division=0),
                  "recall": recall_score(y_val, pred),
                  "f1": f1_score(y_val, pred, zero_division=0),
                  "f2": fbeta_score(y_val, pred, beta=2, zero_division=0),
                  "flagged_pct": 100 * pred.mean()})
sweep = pd.DataFrame(sweep)
sweep.to_csv(ROOT / "reports" / "threshold_sweep.csv", index=False)
best_thr = float(sweep.loc[sweep["f2"].idxmax(), "threshold"])
print(f"Chosen threshold (max F2 on validation): {best_thr}")

plt.figure(figsize=(7, 4))
for col in ["precision", "recall", "f1", "f2"]:
    plt.plot(sweep["threshold"], sweep[col], label=col)
plt.axvline(best_thr, ls="--", color="grey", label=f"chosen = {best_thr}")
plt.xlabel("Threshold")
plt.title(f"Threshold sweep on validation - {best_name}")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "09_threshold_sweep.png")
plt.close()

# ---------- 6. Final evaluation on the untouched test set ----------
test_rows = []
plt.figure(figsize=(11, 4.5))
ax_roc, ax_pr = plt.subplot(1, 2, 1), plt.subplot(1, 2, 2)
for name, pipe in fitted.items():
    prob = pipe.predict_proba(X_test)[:, 1]
    test_rows.append({"model": name, "threshold": 0.5, **metrics(y_test, prob)})
    fpr, tpr, _ = roc_curve(y_test, prob)
    pr, rc, _ = precision_recall_curve(y_test, prob)
    ax_roc.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_test, prob):.3f})")
    ax_pr.plot(rc, pr, label=f"{name} ({average_precision_score(y_test, prob):.3f})")
ax_roc.plot([0, 1], [0, 1], ls="--", color="grey")
ax_roc.set(title="ROC curve (test)", xlabel="False positive rate", ylabel="True positive rate")
ax_pr.axhline(y_test.mean(), ls="--", color="grey", label="baseline")
ax_pr.set(title="Precision-Recall curve (test)", xlabel="Recall", ylabel="Precision")
ax_roc.legend(fontsize=8)
ax_pr.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "10_roc_pr_curves.png")
plt.close()

test_prob = best.predict_proba(X_test)[:, 1]
tuned = metrics(y_test, test_prob, best_thr)
test_rows.append({"model": f"{best_name} (tuned)", "threshold": best_thr, **tuned})
comparison = pd.DataFrame(test_rows).round(4)
comparison.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
print("\nTest-set comparison:\n", comparison.to_string(index=False))

cm = confusion_matrix(y_test, (test_prob >= best_thr).astype(int))
plt.figure(figsize=(4.5, 4))
plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.xticks([0, 1], ["Pred retained", "Pred churn"])
plt.yticks([0, 1], ["Actual retained", "Actual churn"])
plt.title(f"Confusion matrix (thr={best_thr})")
plt.tight_layout()
plt.savefig(FIG / "11_confusion_matrix.png")
plt.close()

# ---------- 7. Feature importance ----------
names = best.named_steps["prep"].get_feature_names_out()
names = [n.split("__", 1)[1] for n in names]
model = best.named_steps["model"]
imp = model.feature_importances_ if hasattr(model, "feature_importances_") else np.abs(model.coef_[0])
importance = pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False)
importance.to_csv(ROOT / "reports" / "feature_importance.csv", index=False)
top = importance.head(15)[::-1]
plt.figure(figsize=(7, 5.5))
plt.barh(top["feature"], top["importance"], color="#4C78A8")
plt.title(f"Top 15 churn drivers - {best_name}")
plt.tight_layout()
plt.savefig(FIG / "12_feature_importance.png")
plt.close()

# ---------- 8. Customer-level risk report ----------
# High = above the business threshold (these get flagged), Medium = at least half of it.
def risk_band(p, thr=best_thr):
    return np.where(p >= thr, "High", np.where(p >= thr / 2, "Medium", "Low"))

all_prob = best.predict_proba(X)[:, 1]
risk = pd.DataFrame({ID_COL: df[ID_COL], "churn_probability": all_prob.round(4),
                     "risk_category": risk_band(all_prob),
                     "in_test_set": df.index.isin(X_test.index),
                     "actual_churn_90d": y})
risk = risk.sort_values("churn_probability", ascending=False)
risk.to_csv(ROOT / "data" / "churn_risk_report.csv", index=False)
band_summary = (risk.groupby("risk_category")
                .agg(customers=(ID_COL, "count"), actual_churn_rate=("actual_churn_90d", "mean"))
                .reindex(["High", "Medium", "Low"]))
print("\nRisk bands:\n", band_summary)

# ---------- 9. Save model + metadata for the Streamlit app ----------
joblib.dump(best, ROOT / "models" / "churn_model.joblib")
meta = {
    "best_model": best_name,
    "threshold": best_thr,
    "medium_threshold": best_thr / 2,
    "test_metrics_tuned": {k: round(v, 4) for k, v in tuned.items()},
    "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in CAT_COLS},
    "numeric_defaults": {c: float(df[c].median()) for c in NUM_COLS},
    "numeric_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUM_COLS},
    "risk_band_counts": band_summary["customers"].fillna(0).astype(int).to_dict(),
}
(ROOT / "models" / "metadata.json").write_text(json.dumps(meta, indent=2))
print("\nSaved model -> models/churn_model.joblib")
