import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parent.parent
USER = os.getenv("MYSQL_USER", "root")
PASSWORD = os.getenv("MYSQL_PASSWORD", "")
HOST = os.getenv("MYSQL_HOST", "localhost")
PORT = int(os.getenv("MYSQL_PORT", "3306"))
DB = os.getenv("MYSQL_DB", "fintech_churn")

# URL.create handles special characters like @ or # in passwords
server_url = URL.create("mysql+pymysql", username=USER, password=PASSWORD, host=HOST, port=PORT)
with create_engine(server_url).begin() as conn:
    conn.execute(text(f"CREATE DATABASE IF NOT EXISTS {DB}"))

engine = create_engine(server_url.set(database=DB))

tables = {
    "customers_cleaned": ROOT / "data" / "cleaned.csv",
    "churn_risk_report": ROOT / "data" / "churn_risk_report.csv",
}
for table, path in tables.items():
    if not path.exists():
        print(f"Skipping {table}: {path.name} not found (run the earlier steps first)")
        continue
    df = pd.read_csv(path)
    df.to_sql(table, engine, if_exists="replace", index=False, chunksize=5000, method="multi")
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE {table} ADD INDEX idx_customer (customer_id(64))"
                          if df["customer_id"].dtype == object
                          else f"ALTER TABLE {table} ADD INDEX idx_customer (customer_id)"))
        n = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
    print(f"{table}: {n:,} rows loaded into {DB}")

# A few sample business queries to show in the report / viva
queries = {
    "Churn rate by region": """
        SELECT region, COUNT(*) AS customers, ROUND(100*AVG(churn_90d), 2) AS churn_rate_pct
        FROM customers_cleaned GROUP BY region ORDER BY churn_rate_pct DESC""",
    "Churn rate by app plan": """
        SELECT app_plan, COUNT(*) AS customers, ROUND(100*AVG(churn_90d), 2) AS churn_rate_pct
        FROM customers_cleaned GROUP BY app_plan ORDER BY churn_rate_pct DESC""",
}
for title, q in queries.items():
    print(f"\n{title}\n", pd.read_sql(text(q), engine).to_string(index=False))
