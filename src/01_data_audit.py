import json
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/raw/Online Retail.xlsx")
OUTPUT_PATH = Path("results/data_quality_report.json")

print("Loading UCI Online Retail dataset...")

df = pd.read_excel(
    DATA_PATH,
    dtype={
        "InvoiceNo": "string",
        "StockCode": "string",
        "CustomerID": "string"
    }
)

cancelled = df["InvoiceNo"].str.startswith("C", na=False)

report = {
    "dataset": "UCI Online Retail",
    "total_records": int(len(df)),
    "total_columns": int(len(df.columns)),
    "unique_invoices": int(df["InvoiceNo"].nunique()),
    "unique_products": int(df["StockCode"].nunique()),
    "unique_customers": int(df["CustomerID"].nunique()),
    "missing_values": {
        col: int(count)
        for col, count in df.isna().sum().items()
    },
    "duplicate_rows": int(df.duplicated().sum()),
    "cancelled_invoice_rows": int(cancelled.sum()),
    "cancelled_unique_invoices": int(df.loc[cancelled, "InvoiceNo"].nunique()),
    "negative_quantity_rows": int((df["Quantity"] < 0).sum()),
    "zero_quantity_rows": int((df["Quantity"] == 0).sum()),
    "negative_price_rows": int((df["UnitPrice"] < 0).sum()),
    "zero_price_rows": int((df["UnitPrice"] == 0).sum()),
    "positive_quantity_rows": int((df["Quantity"] > 0).sum()),
    "positive_price_rows": int((df["UnitPrice"] > 0).sum()),
    "date_range": {
        "start": str(df["InvoiceDate"].min()),
        "end": str(df["InvoiceDate"].max())
    }
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(json.dumps(report, indent=4), encoding="utf-8")

print("\n" + "=" * 60)
print("MARKETBASKET AI - DATA QUALITY REPORT")
print("=" * 60)

for key, value in report.items():
    print(f"\n{key}:")
    if isinstance(value, dict):
        for subkey, subvalue in value.items():
            print(f"  {subkey}: {subvalue}")
    else:
        print(f"  {value}")

print("\n" + "=" * 60)
print(f"Report saved to: {OUTPUT_PATH}")
print("=" * 60)
