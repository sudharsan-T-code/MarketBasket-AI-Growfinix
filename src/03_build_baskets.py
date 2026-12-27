import json
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from scipy.sparse import save_npz

INPUT_PATH = Path("data/processed/cleaned_transactions.csv")
OUTPUT_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

print("Loading cleaned transactions...")

df = pd.read_csv(
    INPUT_PATH,
    dtype={
        "InvoiceNo": "string",
        "StockCode": "string"
    }
)

# Build one basket per invoice
print("Building transaction baskets...")

basket_data = (
    df.groupby("InvoiceNo", sort=True)
    .agg(
        InvoiceDate=("InvoiceDate", "min"),
        Country=("Country", "first"),
        Products=("StockCode", lambda values: sorted(set(values)))
    )
)

transactions = basket_data["Products"].tolist()

# Encode products using sparse one-hot encoding
print("Generating sparse transaction matrix...")

encoder = TransactionEncoder()
encoded_array = encoder.fit(transactions).transform(
    transactions,
    sparse=True
)

transaction_matrix = encoded_array.tocsr()

# Save sparse matrix
save_npz(
    OUTPUT_DIR / "transaction_matrix.npz",
    transaction_matrix
)

# Save transaction metadata
transaction_metadata = basket_data.drop(
    columns=["Products"]
).reset_index()

transaction_metadata["ItemCount"] = [
    len(products) for products in transactions
]

transaction_metadata.to_csv(
    OUTPUT_DIR / "basket_transactions.csv",
    index=False
)

# Save product catalog in the exact matrix column order
product_catalog = (
    df.groupby("StockCode", as_index=False)
    .agg(
        Description=("Description", "first"),
        TotalUnitsSold=("Quantity", "sum"),
        TransactionCount=("InvoiceNo", "nunique")
    )
)

product_catalog = (
    product_catalog
    .set_index("StockCode")
    .reindex(encoder.columns_)
    .reset_index()
)

product_catalog.to_csv(
    OUTPUT_DIR / "product_catalog.csv",
    index=False
)

# Generate top-selling products by transaction frequency
top_products = (
    product_catalog
    .sort_values("TransactionCount", ascending=False)
    .head(20)
)

top_products.to_csv(
    RESULTS_DIR / "top_20_products.csv",
    index=False
)

# Calculate matrix statistics
rows, columns = transaction_matrix.shape
total_cells = rows * columns
density = transaction_matrix.nnz / total_cells

item_counts = transaction_metadata["ItemCount"]

summary = {
    "total_transactions": int(rows),
    "unique_products": int(columns),
    "matrix_shape": [int(rows), int(columns)],
    "nonzero_entries": int(transaction_matrix.nnz),
    "matrix_density": round(float(density), 6),
    "average_items_per_transaction": round(float(item_counts.mean()), 2),
    "median_items_per_transaction": float(item_counts.median()),
    "minimum_items_per_transaction": int(item_counts.min()),
    "maximum_items_per_transaction": int(item_counts.max()),
    "sparse_matrix_format": transaction_matrix.format
}

(RESULTS_DIR / "basket_summary.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

# Validate outputs
assert rows == df["InvoiceNo"].nunique()
assert columns == df["StockCode"].nunique()
assert transaction_matrix.nnz > 0
assert np.all(np.asarray(transaction_matrix.sum(axis=1)).ravel() > 0)

print("\n" + "=" * 60)
print("MARKETBASKET AI - TRANSACTION MATRIX SUMMARY")
print("=" * 60)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nTOP 10 PRODUCTS BY TRANSACTION FREQUENCY")
print(
    top_products.head(10)[
        ["StockCode", "Description", "TransactionCount"]
    ].to_string(index=False)
)

print("\nValidation: PASSED")
print("Transaction matrix and metadata saved successfully.")
print("=" * 60)
