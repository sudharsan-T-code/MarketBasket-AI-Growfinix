import json
from pathlib import Path

import pandas as pd

INPUT_PATH = Path("data/raw/Online Retail.xlsx")
OUTPUT_PATH = Path("data/processed/cleaned_transactions.csv")
REPORT_PATH = Path("results/cleaning_summary.json")

print("Loading original retail dataset...")

df = pd.read_excel(
    INPUT_PATH,
    dtype={
        "InvoiceNo": "string",
        "StockCode": "string",
        "CustomerID": "string"
    }
)

raw_rows = len(df)

# Standardize text fields
df["InvoiceNo"] = df["InvoiceNo"].str.strip()
df["StockCode"] = df["StockCode"].str.strip()
df["Description"] = df["Description"].str.strip().str.upper()

# Convert numeric fields safely
df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")

# 1. Remove exact duplicate records
exact_duplicates = int(df.duplicated().sum())
df = df.drop_duplicates().copy()

# 2. Remove cancelled invoices
cancelled_mask = df["InvoiceNo"].str.upper().str.startswith("C", na=False)
cancelled_removed = int(cancelled_mask.sum())
df = df.loc[~cancelled_mask].copy()

# 3. Retain positive quantities
invalid_quantity_mask = df["Quantity"].isna() | (df["Quantity"] <= 0)
invalid_quantity_removed = int(invalid_quantity_mask.sum())
df = df.loc[~invalid_quantity_mask].copy()

# 4. Retain positive unit prices
invalid_price_mask = df["UnitPrice"].isna() | (df["UnitPrice"] <= 0)
invalid_price_removed = int(invalid_price_mask.sum())
df = df.loc[~invalid_price_mask].copy()

# 5. Remove missing or blank product descriptions
invalid_description_mask = (
    df["Description"].isna()
    | df["Description"].eq("")
)
invalid_description_removed = int(invalid_description_mask.sum())
df = df.loc[~invalid_description_mask].copy()

# 6. Aggregate repeated product entries within each invoice
rows_before_aggregation = len(df)

cleaned = (
    df.groupby(["InvoiceNo", "StockCode"], as_index=False)
    .agg(
        Description=("Description", "first"),
        Quantity=("Quantity", "sum"),
        InvoiceDate=("InvoiceDate", "min"),
        UnitPrice=("UnitPrice", "mean"),
        Country=("Country", "first")
    )
)

repeated_invoice_product_rows = (
    rows_before_aggregation - len(cleaned)
)

# Sort for consistent output
cleaned = cleaned.sort_values(
    ["InvoiceNo", "Description"]
).reset_index(drop=True)

# 7. Validate the cleaned dataset
assert cleaned["InvoiceNo"].notna().all()
assert cleaned["StockCode"].notna().all()
assert cleaned["Description"].notna().all()
assert (cleaned["Quantity"] > 0).all()
assert (cleaned["UnitPrice"] > 0).all()
assert not cleaned.duplicated(
    subset=["InvoiceNo", "StockCode"]
).any()

# 8. Save cleaned transactions
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

cleaned.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8"
)

# 9. Generate cleaning report
report = {
    "project": "MarketBasket AI",
    "original_records": int(raw_rows),
    "exact_duplicates_removed": exact_duplicates,
    "cancelled_invoice_rows_removed": cancelled_removed,
    "invalid_quantity_rows_removed": invalid_quantity_removed,
    "invalid_price_rows_removed": invalid_price_removed,
    "invalid_description_rows_removed": invalid_description_removed,
    "repeated_invoice_product_rows_combined": int(
        repeated_invoice_product_rows
    ),
    "final_cleaned_records": int(len(cleaned)),
    "unique_transactions": int(cleaned["InvoiceNo"].nunique()),
    "unique_products": int(cleaned["StockCode"].nunique()),
    "unique_countries": int(cleaned["Country"].nunique()),
    "missing_customer_ids_retained_as_unneeded_metadata": True,
    "output_file": str(OUTPUT_PATH)
}

REPORT_PATH.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("MARKETBASKET AI - CLEANING REPORT")
print("=" * 60)

for key, value in report.items():
    print(f"{key}: {value}")

print("\nData validation: PASSED")
print(f"Cleaned dataset: {OUTPUT_PATH}")
print(f"Cleaning report: {REPORT_PATH}")
print("=" * 60)
