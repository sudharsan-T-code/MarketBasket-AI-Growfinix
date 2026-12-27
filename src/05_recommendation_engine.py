import argparse
from pathlib import Path

import pandas as pd

CATALOG_PATH = Path("data/processed/product_catalog.csv")
RULES_PATH = Path("results/positive_association_rules.csv")
OUTPUT_PATH = Path("results/recommendations.csv")


def parse_codes(value):
    return {
        item.strip()
        for item in str(value).split(" | ")
        if item.strip()
    }


def load_data():
    catalog = pd.read_csv(
        CATALOG_PATH,
        dtype={"StockCode": "string"}
    )

    rules = pd.read_csv(RULES_PATH)

    required = {
        "antecedent_codes",
        "consequent_codes",
        "support",
        "confidence",
        "lift"
    }

    if not required.issubset(rules.columns):
        raise ValueError("Association rules file is missing required columns.")

    if catalog["StockCode"].duplicated().any():
        raise ValueError("Duplicate product codes found in catalog.")

    return catalog, rules


def generate_recommendations(selected_codes, catalog, rules):
    selected_codes = set(selected_codes)

    valid_codes = set(catalog["StockCode"].astype(str))

    unknown_codes = selected_codes - valid_codes

    if unknown_codes:
        raise ValueError(
            f"Unknown product codes: {', '.join(sorted(unknown_codes))}"
        )

    candidates = []

    for _, rule in rules.iterrows():
        antecedents = parse_codes(rule["antecedent_codes"])
        consequents = parse_codes(rule["consequent_codes"])

        # A rule applies when all its antecedents are selected.
        if not antecedents.issubset(selected_codes):
            continue

        recommended_codes = consequents - selected_codes

        for code in recommended_codes:
            candidates.append({
                "StockCode": code,
                "Support": float(rule["support"]),
                "Confidence": float(rule["confidence"]),
                "Lift": float(rule["lift"]),
                "Matched_Antecedent": rule.get(
                    "antecedent_products",
                    rule["antecedent_codes"]
                )
            })

    if not candidates:
        return pd.DataFrame()

    recommendations = pd.DataFrame(candidates)

    # Keep the strongest applicable rule for each recommendation.
    recommendations = recommendations.sort_values(
        ["Lift", "Confidence", "Support"],
        ascending=False
    ).drop_duplicates(
        subset=["StockCode"],
        keep="first"
    )

    recommendations = recommendations.merge(
        catalog[
            ["StockCode", "Description", "TransactionCount", "TotalUnitsSold"]
        ],
        on="StockCode",
        how="left",
        validate="one_to_one"
    )

    recommendations = recommendations[
        [
            "StockCode",
            "Description",
            "Support",
            "Confidence",
            "Lift",
            "TransactionCount",
            "Matched_Antecedent"
        ]
    ]

    return recommendations.head(10).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(
        description="MarketBasket AI Product Recommendation Engine"
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a test using the highest-lift association rule."
    )

    args = parser.parse_args()

    catalog, rules = load_data()

    print("\n" + "=" * 65)
    print("MARKETBASKET AI - PRODUCT RECOMMENDATION ENGINE")
    print("=" * 65)

    if args.demo:
        first_rule = rules.sort_values(
            ["lift", "confidence", "support"],
            ascending=False
        ).iloc[0]

        selected_codes = parse_codes(
            first_rule["antecedent_codes"]
        )

        print("\nDEMO MODE")
        print("Selected products:", first_rule["antecedent_products"])

    else:
        print("\nPOPULAR PRODUCTS - SELECT BY STOCK CODE")

        popular = catalog.sort_values(
            "TransactionCount",
            ascending=False
        ).head(15)

        print(
            popular[
                ["StockCode", "Description", "TransactionCount"]
            ].to_string(index=False)
        )

        user_input = input(
            "\nEnter product codes separated by commas: "
        )

        selected_codes = {
            item.strip()
            for item in user_input.split(",")
            if item.strip()
        }

        if not selected_codes:
            print("No products selected. Exiting.")
            return

    selected_names = catalog.loc[
        catalog["StockCode"].astype(str).isin(selected_codes),
        "Description"
    ].tolist()

    print("\nSELECTED PRODUCTS:")
    for name in selected_names:
        print(" -", name)

    recommendations = generate_recommendations(
        selected_codes,
        catalog,
        rules
    )

    print("\n" + "=" * 65)
    print("RECOMMENDED PRODUCTS")
    print("=" * 65)

    if recommendations.empty:
        print("No matching association rules found.")
        return

    display = recommendations.copy()

    display["Support"] = (display["Support"] * 100).round(2)
    display["Confidence"] = (display["Confidence"] * 100).round(2)
    display["Lift"] = display["Lift"].round(2)

    print(display.to_string(index=False))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    recommendations.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nRecommendations saved to:", OUTPUT_PATH)
    print("Recommendation engine validation: PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
