"""Step 1 - Data cleaning & preprocessing.

Run from the project folder:   python src/01_data_cleaning.py
Input : data/raw.csv          (the dataset from the Drive link, renamed)
Output: data/cleaned.csv, reports/cleaning_report.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))
from features import BIN_COLS, CAT_COLS, ID_COL, MONEY_COLS, NUM_COLS, TARGET, COUNT_COLS

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw.csv"
OUT = ROOT / "data" / "cleaned.csv"
REPORT = ROOT / "reports" / "cleaning_report.json"

report = {}

# ---------- 1. Load ----------
df = pd.read_csv(RAW)
df.columns = df.columns.str.strip().str.lower()
report["raw_shape"] = list(df.shape)
print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")

missing_cols = [c for c in [ID_COL, TARGET, *NUM_COLS, *BIN_COLS, *CAT_COLS] if c not in df.columns]
if missing_cols:
    raise SystemExit(f"These expected columns are missing from the CSV: {missing_cols}")

# ---------- 2. Data types ----------
for c in NUM_COLS + BIN_COLS + [TARGET]:
    df[c] = pd.to_numeric(df[c], errors="coerce")  # junk text such as "abc" -> NaN

for c in CAT_COLS:
    s = df[c].astype("object").where(df[c].notna(), None)
    s = s.map(lambda v: str(v).strip().title() if v is not None else None)
    # placeholders that mean "missing"
    s = s.replace({"": None, "Nan": None, "None": None, "Null": None, "Na": None, "?": None, "-": None})
    df[c] = s

report["missing_before"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}

# ---------- 3. Duplicates ----------
n = len(df)
df = df.drop_duplicates()
report["exact_duplicate_rows_removed"] = n - len(df)
n = len(df)
df = df.drop_duplicates(subset=ID_COL, keep="first")
report["duplicate_customer_ids_removed"] = n - len(df)

# ---------- 4. Target must be 0 or 1 ----------
n = len(df)
df = df[df[TARGET].isin([0, 1])].copy()
df[TARGET] = df[TARGET].astype(int)
report["rows_dropped_invalid_target"] = n - len(df)

# ---------- 5. Invalid values -> NaN (then imputed) ----------
invalid = {}
rules = {
    "age": (df["age"] < 18) | (df["age"] > 100),
}
for c in MONEY_COLS:
    rules[c] = df[c] < 0
for c in COUNT_COLS:
    rules[c] = df[c] < 0
for c in BIN_COLS:
    rules[c] = ~df[c].isin([0, 1]) & df[c].notna()
for c, mask in rules.items():
    invalid[c] = int(mask.sum())
    df.loc[mask, c] = np.nan
report["invalid_values_set_to_missing"] = {k: v for k, v in invalid.items() if v > 0}

# ---------- 6. Impute missing values ----------
# Medians for numeric columns (robust to skew), mode for categoricals and 0/1 flags
imputed = {}
for c in NUM_COLS:
    k = int(df[c].isna().sum())
    if k:
        df[c] = df[c].fillna(df[c].median())
        imputed[c] = f"{k} filled with median"
for c in BIN_COLS + CAT_COLS:
    k = int(df[c].isna().sum())
    if k:
        df[c] = df[c].fillna(df[c].mode()[0])
        imputed[c] = f"{k} filled with mode"
report["imputation"] = imputed

for c in ["age", *COUNT_COLS, *BIN_COLS]:
    df[c] = df[c].round().astype(int)

# ---------- 7. Outliers with the IQR rule ----------
# Count outliers in every numeric column; cap (winsorize) only the money columns.
# Income/balance/spend are naturally right-skewed: extreme values are usually real
# wealthy customers, so we cap instead of deleting rows. Count columns are kept as-is
# because a very high ticket or failed-payment count is itself a churn signal.
outliers = {}
for c in NUM_COLS:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    action = "kept"
    if c in MONEY_COLS and n_out:
        df[c] = df[c].clip(lower=max(lo, 0), upper=hi)
        action = "capped"
    outliers[c] = {"count": n_out, "pct": round(100 * n_out / len(df), 2),
                   "lower": round(float(lo), 2), "upper": round(float(hi), 2), "action": action}
report["outliers_iqr"] = outliers

# ---------- 8. Save ----------
report["final_shape"] = list(df.shape)
report["churn_rate_pct"] = round(100 * df[TARGET].mean(), 2)
report["category_values"] = {c: sorted(df[c].unique().tolist()) for c in CAT_COLS}

OUT.parent.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)
REPORT.write_text(json.dumps(report, indent=2))

print(json.dumps(report, indent=2))
print(f"\nSaved cleaned data -> {OUT}")
