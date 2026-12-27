import json
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from scipy.sparse import load_npz

MATRIX_PATH = Path("data/processed/transaction_matrix.npz")
CATALOG_PATH = Path("data/processed/product_catalog.csv")
RESULTS_DIR = Path("results")

MIN_SUPPORT = 0.01
MIN_CONFIDENCE = 0.30
MAX_ITEMSET_LENGTH = 3


def main():
    print("Loading transaction matrix...")

    matrix = load_npz(MATRIX_PATH).tocsr()

    catalog = pd.read_csv(
        CATALOG_PATH,
        dtype={"StockCode": "string"}
    )

    product_codes = catalog["StockCode"].astype(str).tolist()
    total_transactions = matrix.shape[0]

    assert matrix.shape[1] == len(product_codes)

    # Filter products below minimum support
    print("Calculating product support...")

    product_support = (
        np.asarray(matrix.sum(axis=0)).ravel()
        / total_transactions
    )

    frequent_mask = product_support >= MIN_SUPPORT

    filtered_matrix = matrix[:, frequent_mask].tocsr()

    filtered_codes = [
        code
        for code, keep in zip(product_codes, frequent_mask)
        if keep
    ]

    print(f"Original products: {len(product_codes):,}")
    print(f"Products meeting minimum support: {len(filtered_codes):,}")
    print(f"Transactions: {total_transactions:,}")

    if len(filtered_codes) < 2:
        raise RuntimeError("Insufficient frequent products.")

    # Create sparse transaction DataFrame
    print("\nPreparing sparse transaction DataFrame...")

    basket_df = pd.DataFrame.sparse.from_spmatrix(
        filtered_matrix,
        columns=filtered_codes
    )

    # Run Apriori
    print("\nRunning Apriori algorithm...")

    frequent_itemsets = apriori(
        basket_df,
        min_support=MIN_SUPPORT,
        use_colnames=True,
        max_len=MAX_ITEMSET_LENGTH,
        low_memory=True
    )

    if frequent_itemsets.empty:
        raise RuntimeError("No frequent itemsets discovered.")

    # CRITICAL FIX: Add length immediately to the original DataFrame.
    frequent_itemsets["length"] = (
        frequent_itemsets["itemsets"].map(len).astype(int)
    )

    print(
        f"Frequent itemsets discovered: "
        f"{len(frequent_itemsets):,}"
    )

    print(
        "Itemset length column created:",
        "length" in frequent_itemsets.columns
    )

    # Product descriptions
    description_map = dict(
        zip(
            catalog["StockCode"].astype(str),
            catalog["Description"].fillna("Unknown product")
        )
    )

    def format_codes(items):
        return " | ".join(sorted(items))

    def format_names(items):
        return " + ".join(
            description_map.get(code, code)
            for code in sorted(items)
        )

    # Export frequent itemsets
    print("\nPreparing frequent itemsets...")

    itemsets_output = frequent_itemsets.copy()

    itemsets_output["item_codes"] = (
        itemsets_output["itemsets"].apply(format_codes)
    )

    itemsets_output["products"] = (
        itemsets_output["itemsets"].apply(format_names)
    )

    itemsets_output = itemsets_output.drop(
        columns=["itemsets"]
    )

    itemsets_output = itemsets_output.sort_values(
        ["support", "length"],
        ascending=[False, True]
    )

    itemsets_output.to_csv(
        RESULTS_DIR / "frequent_itemsets.csv",
        index=False
    )

    # Generate association rules
    print("\nGenerating association rules...")

    if not (frequent_itemsets["length"] >= 2).any():
        raise RuntimeError("No frequent product combinations found.")

    rules = association_rules(
        frequent_itemsets[["support", "itemsets"]],
        num_itemsets=total_transactions,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE
    )

    print(f"Association rules generated: {len(rules):,}")

    if rules.empty:
        raise RuntimeError(
            "No rules met the minimum confidence threshold."
        )

    # Convert product combinations into readable names
    rules["antecedent_codes"] = (
        rules["antecedents"].apply(format_codes)
    )

    rules["consequent_codes"] = (
        rules["consequents"].apply(format_codes)
    )

    rules["antecedent_products"] = (
        rules["antecedents"].apply(format_names)
    )

    rules["consequent_products"] = (
        rules["consequents"].apply(format_names)
    )

    rules_output = rules.drop(
        columns=["antecedents", "consequents"]
    )

    rules_output = rules_output.sort_values(
        ["lift", "confidence", "support"],
        ascending=False
    )

    rules_output.to_csv(
        RESULTS_DIR / "association_rules.csv",
        index=False
    )

    # Retain rules with positive association
    positive_rules = rules_output.loc[
        rules_output["lift"] > 1.0
    ].copy()

    positive_rules.to_csv(
        RESULTS_DIR / "positive_association_rules.csv",
        index=False
    )

    top_rules = positive_rules.head(25)

    top_rules.to_csv(
        RESULTS_DIR / "top_25_association_rules.csv",
        index=False
    )

    # Calculate summary
    summary = {
        "algorithm": "Apriori",
        "minimum_support": MIN_SUPPORT,
        "minimum_confidence": MIN_CONFIDENCE,
        "maximum_itemset_length": MAX_ITEMSET_LENGTH,
        "transactions_analyzed": int(total_transactions),
        "original_products": int(len(product_codes)),
        "products_after_support_filter": int(len(filtered_codes)),
        "frequent_itemsets_discovered": int(len(frequent_itemsets)),
        "frequent_single_itemsets": int(
            (frequent_itemsets["length"] == 1).sum()
        ),
        "frequent_pairs": int(
            (frequent_itemsets["length"] == 2).sum()
        ),
        "frequent_triplets": int(
            (frequent_itemsets["length"] == 3).sum()
        ),
        "association_rules_generated": int(len(rules)),
        "positive_lift_rules": int(len(positive_rules)),
        "highest_lift": (
            round(float(positive_rules["lift"].max()), 4)
            if not positive_rules.empty else None
        )
    }

    (RESULTS_DIR / "apriori_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    # Display results
    print("\n" + "=" * 70)
    print("MARKETBASKET AI - APRIORI MINING RESULTS")
    print("=" * 70)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nTOP 10 POSITIVE ASSOCIATION RULES")

    display_columns = [
        "antecedent_products",
        "consequent_products",
        "support",
        "confidence",
        "lift"
    ]

    print(
        top_rules.head(10)[display_columns].to_string(index=False)
    )

    print("\nVALIDATION: PASSED")
    print("All Apriori output files generated successfully.")
    print("=" * 70)


if __name__ == "__main__":
    main()
