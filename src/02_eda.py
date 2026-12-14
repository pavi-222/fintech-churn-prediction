import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))
from features import BIN_COLS, CAT_COLS, NUM_COLS, TARGET, add_features

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

df = add_features(pd.read_csv(ROOT / "data" / "cleaned.csv"))
churn_rate = df[TARGET].mean()
summary = {"rows": len(df), "churn_rate_pct": round(100 * churn_rate, 2)}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
C0, C1 = "#4C78A8", "#E45756"


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name)
    plt.close()


# 1. Target distribution
counts = df[TARGET].value_counts().sort_index()
plt.figure(figsize=(6, 4))
plt.bar(["Retained (0)", "Churned (1)"], counts.values, color=[C0, C1])
for i, v in enumerate(counts.values):
    plt.text(i, v, f"{v:,}\n({100 * v / len(df):.1f}%)", ha="center", va="bottom")
plt.ylim(0, counts.max() * 1.25)
plt.title("Churn distribution (churn_90d)")
save("01_churn_distribution.png")

# 2. Numeric features: churned vs retained (medians + boxplots)
compare = df.groupby(TARGET)[NUM_COLS + ["friction_score"]].median().T
compare.columns = ["retained_median", "churned_median"]
summary["median_by_churn"] = compare.round(2).to_dict(orient="index")

fig, axes = plt.subplots(3, 3, figsize=(13, 10))
for ax, c in zip(axes.ravel(), NUM_COLS):
    data = [df.loc[df[TARGET] == 0, c], df.loc[df[TARGET] == 1, c]]
    ax.boxplot(data, tick_labels=["Retained", "Churned"], showfliers=False,
               patch_artist=True, boxprops={"facecolor": "#dbe6f1"})
    ax.set_title(c)
fig.suptitle("Numeric features: retained vs churned (outliers hidden)")
save("02_numeric_vs_churn.png")

# 3. Churn rate by category
cat_rates = {}
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, c in zip(axes.ravel(), CAT_COLS):
    r = df.groupby(c)[TARGET].mean().sort_values(ascending=False) * 100
    cat_rates[c] = r.round(2).to_dict()
    ax.bar(r.index.astype(str), r.values, color=C1)
    ax.axhline(100 * churn_rate, ls="--", color="grey", label="overall")
    ax.set_title(f"Churn rate by {c}")
    ax.set_ylabel("% churned")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
save("03_churn_by_category.png")
summary["churn_rate_by_category_pct"] = cat_rates

# 4. Churn rate by product-engagement flags
flag_rates = {c: (df.groupby(c)[TARGET].mean() * 100).round(2).to_dict() for c in BIN_COLS}
summary["churn_rate_by_flag_pct"] = flag_rates
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, c in zip(axes, BIN_COLS):
    r = df.groupby(c)[TARGET].mean() * 100
    ax.bar(["No (0)", "Yes (1)"], r.values, color=[C1, C0])
    ax.set_title(f"Churn rate by {c}")
    ax.set_ylabel("% churned")
save("04_churn_by_flags.png")

# 5. Churn rate by days since last login (engagement decay)
bins = [-1, 7, 15, 30, 60, 90, np.inf]
labels = ["0-7", "8-15", "16-30", "31-60", "61-90", "90+"]
df["login_bucket"] = pd.cut(df["days_since_last_login"], bins=bins, labels=labels)
r = df.groupby("login_bucket", observed=False)[TARGET].mean() * 100
summary["churn_rate_by_login_bucket_pct"] = r.round(2).to_dict()
plt.figure(figsize=(7, 4))
plt.plot(labels, r.values, marker="o", color=C1)
plt.title("Churn rate vs days since last login")
plt.xlabel("Days since last login")
plt.ylabel("% churned")
save("05_churn_by_login_recency.png")

# 6. Churn rate by failed payments and support tickets
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, c in zip(axes, ["failed_payments_6m", "support_tickets_6m"]):
    capped = df[c].clip(upper=5)
    r = df.groupby(capped)[TARGET].mean() * 100
    ax.bar([str(int(i)) if i < 5 else "5+" for i in r.index], r.values, color=C1)
    ax.set_title(f"Churn rate by {c}")
    ax.set_ylabel("% churned")
save("06_churn_by_friction.png")

# 7. Correlation heatmap
corr_cols = NUM_COLS + BIN_COLS + ["friction_score", TARGET]
corr = df[corr_cols].corr()
plt.figure(figsize=(11, 9))
plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
plt.colorbar(shrink=0.8)
plt.xticks(range(len(corr_cols)), corr_cols, rotation=90)
plt.yticks(range(len(corr_cols)), corr_cols)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.title("Correlation matrix")
save("07_correlation_heatmap.png")
summary["correlation_with_churn"] = corr[TARGET].drop(TARGET).sort_values(
    key=abs, ascending=False).round(3).to_dict()

# 8. Balance distribution by churn
plt.figure(figsize=(7, 4))
for v, col, lab in [(0, C0, "Retained"), (1, C1, "Churned")]:
    plt.hist(df.loc[df[TARGET] == v, "average_balance_inr"], bins=50, alpha=0.55,
             color=col, label=lab, density=True)
plt.title("Average balance distribution")
plt.xlabel("average_balance_inr")
plt.legend()
save("08_balance_distribution.png")

(ROOT / "reports" / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))
print(f"\nCharts saved in {FIG}")
