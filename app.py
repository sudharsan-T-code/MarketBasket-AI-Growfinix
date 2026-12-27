import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# MARKETBASKET AI - CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MarketBasket AI",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        [data-testid="stMetric"] {
            background: rgba(128, 128, 128, 0.08);
            padding: 16px;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.15);
        }

        .main-title {
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: -1px;
        }

        .subtitle {
            color: #888888;
            font-size: 1.05rem;
        }

        .section-title {
            font-size: 1.35rem;
            font-weight: 700;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner="Loading MarketBasket AI data...")
def load_data():

    catalog = pd.read_csv(
        DATA_DIR / "product_catalog.csv",
        dtype={"StockCode": "string"}
    )

    rules = pd.read_csv(
        RESULTS_DIR / "positive_association_rules.csv"
    )

    top_products = pd.read_csv(
        RESULTS_DIR / "top_20_products.csv",
        dtype={"StockCode": "string"}
    )

    transactions = pd.read_csv(
        DATA_DIR / "basket_transactions.csv"
    )

    with open(
        RESULTS_DIR / "basket_summary.json",
        encoding="utf-8"
    ) as file:
        basket_summary = json.load(file)

    with open(
        RESULTS_DIR / "data_quality_report.json",
        encoding="utf-8"
    ) as file:
        quality_report = json.load(file)

    with open(
        RESULTS_DIR / "cleaning_summary.json",
        encoding="utf-8"
    ) as file:
        cleaning_summary = json.load(file)

    with open(
        RESULTS_DIR / "apriori_summary.json",
        encoding="utf-8"
    ) as file:
        apriori_summary = json.load(file)

    return (
        catalog,
        rules,
        top_products,
        transactions,
        basket_summary,
        quality_report,
        cleaning_summary,
        apriori_summary
    )


try:
    (
        catalog,
        rules,
        top_products,
        transactions,
        basket_summary,
        quality_report,
        cleaning_summary,
        apriori_summary
    ) = load_data()

except FileNotFoundError as error:
    st.error(f"Required project file is missing: {error}")
    st.info("Run the data preparation and Apriori scripts first.")
    st.stop()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

description_map = dict(
    zip(
        catalog["StockCode"].astype(str),
        catalog["Description"].fillna("Unknown product")
    )
)


def parse_codes(value):

    return {
        item.strip()
        for item in str(value).split(" | ")
        if item.strip()
    }


def get_recommendations(selected_codes):

    selected_codes = set(selected_codes)

    candidates = []

    for _, rule in rules.iterrows():

        antecedents = parse_codes(rule["antecedent_codes"])
        consequents = parse_codes(rule["consequent_codes"])

        if not antecedents.issubset(selected_codes):
            continue

        recommendations = consequents - selected_codes

        for code in recommendations:

            candidates.append({
                "StockCode": code,
                "Support": float(rule["support"]),
                "Confidence": float(rule["confidence"]),
                "Lift": float(rule["lift"]),
                "Matched Antecedent": rule.get(
                    "antecedent_products",
                    rule["antecedent_codes"]
                )
            })

    if not candidates:
        return pd.DataFrame()

    output = pd.DataFrame(candidates)

    output = output.sort_values(
        ["Lift", "Confidence", "Support"],
        ascending=False
    ).drop_duplicates(
        subset=["StockCode"],
        keep="first"
    )

    output = output.merge(
        catalog[
            [
                "StockCode",
                "Description",
                "TransactionCount",
                "TotalUnitsSold"
            ]
        ],
        on="StockCode",
        how="left",
        validate="one_to_one"
    )

    return output.head(10).reset_index(drop=True)


def percentage(value):
    return f"{value * 100:.2f}%"


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("# 🛒 MarketBasket AI")
st.sidebar.caption("Retail Intelligence & Recommendation Platform")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Product Recommendations",
        "Association Rules",
        "Product Insights",
        "Data Quality"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### ⚙️ Model Configuration")

st.sidebar.metric(
    "Algorithm",
    "Apriori"
)

st.sidebar.metric(
    "Minimum Support",
    percentage(apriori_summary["minimum_support"])
)

st.sidebar.metric(
    "Minimum Confidence",
    percentage(apriori_summary["minimum_confidence"])
)

st.sidebar.divider()

st.sidebar.caption("Dataset: UCI Online Retail")
st.sidebar.caption("Project: Growfinix ML Internship | Task 4")


# ============================================================
# PAGE 1 - OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown(
        '<div class="main-title">MarketBasket AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Discover purchasing patterns, uncover product associations, '
        'and generate intelligent retail recommendations.'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # KPI metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Transactions",
        f'{basket_summary["total_transactions"]:,}'
    )

    col2.metric(
        "Unique Products",
        f'{basket_summary["unique_products"]:,}'
    )

    col3.metric(
        "Frequent Itemsets",
        f'{apriori_summary["frequent_itemsets_discovered"]:,}'
    )

    col4.metric(
        "Association Rules",
        f'{apriori_summary["association_rules_generated"]:,}'
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Top 15 Products")

        chart_data = top_products.head(15).sort_values(
            "TransactionCount",
            ascending=True
        )

        fig = px.bar(
            chart_data,
            x="TransactionCount",
            y="Description",
            orientation="h",
            text="TransactionCount",
            labels={
                "TransactionCount": "Number of Transactions",
                "Description": "Product"
            }
        )

        fig.update_layout(
            height=520,
            yaxis_title=None,
            margin=dict(l=10, r=10, t=20, b=10)
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        st.subheader("Basket Size Distribution")

        fig = px.histogram(
            transactions,
            x="ItemCount",
            nbins=35,
            labels={
                "ItemCount": "Products per Transaction",
                "count": "Transactions"
            }
        )

        fig.update_layout(
            height=520,
            margin=dict(l=10, r=10, t=20, b=10)
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    st.subheader("Top Association Discoveries")

    top_rules = rules.sort_values(
        ["lift", "confidence"],
        ascending=False
    ).head(10)

    st.dataframe(
        top_rules[
            [
                "antecedent_products",
                "consequent_products",
                "support",
                "confidence",
                "lift"
            ]
        ],
        column_config={
            "antecedent_products": "Products Purchased",
            "consequent_products": "Associated Products",
            "support": st.column_config.NumberColumn(
                "Support",
                format="%.3f"
            ),
            "confidence": st.column_config.NumberColumn(
                "Confidence",
                format="%.3f"
            ),
            "lift": st.column_config.NumberColumn(
                "Lift",
                format="%.2f"
            )
        },
        hide_index=True,
        width="stretch"
    )


# ============================================================
# PAGE 2 - PRODUCT RECOMMENDATIONS
# ============================================================

elif page == "Product Recommendations":

    st.title("🎯 Product Recommendation Engine")

    st.write(
        "Select products from a customer's basket to discover "
        "associated products using Apriori association rules."
    )

    product_options = catalog["StockCode"].astype(str).tolist()

    selected_products = st.multiselect(
        "Search and select products",
        options=product_options,
        format_func=lambda code: (
            f"{description_map.get(code, code)} ({code})"
        ),
        placeholder="Search products by name or stock code..."
    )

    st.caption(
        f"{len(selected_products)} product(s) selected."
    )

    if selected_products:

        with st.expander("View selected products", expanded=True):

            for code in selected_products:
                st.write(
                    f"• {description_map.get(code, code)}"
                )

        if st.button(
            "🚀 Generate Recommendations",
            type="primary",
            width="stretch"
        ):

            recommendations = get_recommendations(
                selected_products
            )

            st.session_state["recommendations"] = recommendations
            st.session_state["recommendation_inputs"] = selected_products

    else:
        st.info(
            "Select at least one product to generate recommendations."
        )

    if "recommendations" in st.session_state:

        previous_inputs = st.session_state.get(
            "recommendation_inputs",
            []
        )

        if previous_inputs != selected_products:
            st.info(
                "Your selection has changed. Generate recommendations "
                "again to update the results."
            )

        elif st.session_state["recommendations"].empty:

            st.warning(
                "No matching association rules were found for this basket. "
                "Try another product combination."
            )

        else:

            result = st.session_state["recommendations"]

            st.divider()

            st.subheader("Recommended Products")

            st.success(
                f"{len(result)} product recommendation(s) generated."
            )

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Recommendations",
                len(result)
            )

            m2.metric(
                "Highest Confidence",
                percentage(result["Confidence"].max())
            )

            m3.metric(
                "Highest Lift",
                f'{result["Lift"].max():.2f}'
            )

            display = result.copy()

            display["Support"] = display["Support"] * 100
            display["Confidence"] = display["Confidence"] * 100

            st.dataframe(
                display[
                    [
                        "StockCode",
                        "Description",
                        "Support",
                        "Confidence",
                        "Lift",
                        "Matched Antecedent"
                    ]
                ],
                column_config={
                    "StockCode": "Product Code",
                    "Description": "Recommended Product",
                    "Support": st.column_config.NumberColumn(
                        "Support (%)",
                        format="%.2f%%"
                    ),
                    "Confidence": st.column_config.NumberColumn(
                        "Confidence (%)",
                        format="%.2f%%"
                    ),
                    "Lift": st.column_config.NumberColumn(
                        "Lift",
                        format="%.2f"
                    )
                },
                hide_index=True,
                width="stretch"
            )

            fig = px.bar(
                result,
                x="Lift",
                y="Description",
                orientation="h",
                color="Confidence",
                labels={
                    "Description": "Recommended Product",
                    "Lift": "Association Lift",
                    "Confidence": "Confidence"
                },
                title="Recommendation Strength"
            )

            fig.update_layout(
                height=450,
                yaxis={
                    "categoryorder": "total ascending"
                }
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            csv_data = result.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download Recommendations",
                data=csv_data,
                file_name="marketbasket_recommendations.csv",
                mime="text/csv"
            )


# ============================================================
# PAGE 3 - ASSOCIATION RULES
# ============================================================

elif page == "Association Rules":

    st.title("🔗 Association Rule Explorer")

    st.write(
        "Explore frequent purchasing relationships using "
        "Support, Confidence and Lift."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        min_support = st.slider(
            "Minimum Support",
            min_value=0.0,
            max_value=0.10,
            value=0.01,
            step=0.005,
            format="%.3f"
        )

    with c2:
        min_confidence = st.slider(
            "Minimum Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.30,
            step=0.05
        )

    with c3:
        min_lift = st.slider(
            "Minimum Lift",
            min_value=1.0,
            max_value=80.0,
            value=1.0,
            step=1.0
        )

    filtered_rules = rules.loc[
        (rules["support"] >= min_support)
        & (rules["confidence"] >= min_confidence)
        & (rules["lift"] >= min_lift)
    ].copy()

    st.divider()

    k1, k2, k3 = st.columns(3)

    k1.metric(
        "Matching Rules",
        f"{len(filtered_rules):,}"
    )

    k2.metric(
        "Average Confidence",
        percentage(filtered_rules["confidence"].mean())
        if not filtered_rules.empty else "N/A"
    )

    k3.metric(
        "Maximum Lift",
        f'{filtered_rules["lift"].max():.2f}'
        if not filtered_rules.empty else "N/A"
    )

    if not filtered_rules.empty:

        st.subheader("Filtered Association Rules")

        sort_option = st.selectbox(
            "Sort rules by",
            ["lift", "confidence", "support"]
        )

        filtered_rules = filtered_rules.sort_values(
            sort_option,
            ascending=False
        )

        st.dataframe(
            filtered_rules[
                [
                    "antecedent_products",
                    "consequent_products",
                    "support",
                    "confidence",
                    "lift"
                ]
            ].head(200),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            f"Showing up to 200 of {len(filtered_rules):,} matching rules."
        )

        st.download_button(
            "⬇️ Download Filtered Rules",
            data=filtered_rules.to_csv(index=False).encode("utf-8"),
            file_name="filtered_association_rules.csv",
            mime="text/csv"
        )

        st.divider()

        st.subheader("Support vs Confidence")

        fig = px.scatter(
            filtered_rules,
            x="support",
            y="confidence",
            size="lift",
            color="lift",
            hover_data=[
                "antecedent_products",
                "consequent_products"
            ],
            labels={
                "support": "Support",
                "confidence": "Confidence",
                "lift": "Lift"
            },
            title="Association Rule Distribution"
        )

        fig.update_layout(height=550)

        st.plotly_chart(
            fig,
            width="stretch"
        )

    else:
        st.warning(
            "No rules match the current filters. "
            "Try reducing the thresholds."
        )


# ============================================================
# PAGE 4 - PRODUCT INSIGHTS
# ============================================================

elif page == "Product Insights":

    st.title("📦 Product Intelligence")

    st.write(
        "Analyze individual product performance and discover "
        "related purchasing patterns."
    )

    product_code = st.selectbox(
        "Select a product",
        options=catalog["StockCode"].astype(str).tolist(),
        format_func=lambda code: (
            f"{description_map.get(code, code)} ({code})"
        )
    )

    selected_row = catalog.loc[
        catalog["StockCode"].astype(str) == product_code
    ].iloc[0]

    st.divider()

    a, b, c = st.columns(3)

    a.metric(
        "Transactions Containing Product",
        f'{int(selected_row["TransactionCount"]):,}'
    )

    b.metric(
        "Total Units Sold",
        f'{int(selected_row["TotalUnitsSold"]):,}'
    )

    c.metric(
        "Product Name",
        selected_row["Description"]
    )

    st.divider()

    st.subheader("Associated Purchasing Rules")

    related_rules = rules.loc[
        rules["antecedent_codes"].apply(
            lambda value: product_code in parse_codes(value)
        )
    ].sort_values(
        ["lift", "confidence"],
        ascending=False
    )

    if related_rules.empty:

        st.info(
            "No outgoing association rules found for this product."
        )

    else:

        st.dataframe(
            related_rules[
                [
                    "antecedent_products",
                    "consequent_products",
                    "support",
                    "confidence",
                    "lift"
                ]
            ].head(25),
            hide_index=True,
            width="stretch"
        )

    st.divider()

    st.subheader("Recommendations for This Product")

    recommendations = get_recommendations(
        {product_code}
    )

    if recommendations.empty:

        st.info("No recommendations are available.")

    else:

        st.dataframe(
            recommendations[
                [
                    "StockCode",
                    "Description",
                    "Confidence",
                    "Lift"
                ]
            ],
            hide_index=True,
            width="stretch"
        )


# ============================================================
# PAGE 5 - DATA QUALITY
# ============================================================

elif page == "Data Quality":

    st.title("🧹 Data Quality & Processing")

    st.write(
        "Review the original dataset, cleaning operations "
        "and transaction matrix."
    )

    st.subheader("Original Dataset")

    d1, d2, d3 = st.columns(3)

    d1.metric(
        "Original Records",
        f'{quality_report["total_records"]:,}'
    )

    d2.metric(
        "Original Products",
        f'{quality_report["unique_products"]:,}'
    )

    d3.metric(
        "Original Invoices",
        f'{quality_report["unique_invoices"]:,}'
    )

    st.divider()

    st.subheader("Data Cleaning Summary")

    cleaning_display = pd.DataFrame(
        [
            {
                "Operation": "Original records",
                "Rows": cleaning_summary["original_records"]
            },
            {
                "Operation": "Exact duplicates removed",
                "Rows": cleaning_summary["exact_duplicates_removed"]
            },
            {
                "Operation": "Cancelled invoice rows removed",
                "Rows": cleaning_summary["cancelled_invoice_rows_removed"]
            },
            {
                "Operation": "Invalid quantity rows removed",
                "Rows": cleaning_summary["invalid_quantity_rows_removed"]
            },
            {
                "Operation": "Invalid price rows removed",
                "Rows": cleaning_summary["invalid_price_rows_removed"]
            },
            {
                "Operation": "Invalid descriptions removed",
                "Rows": cleaning_summary["invalid_description_rows_removed"]
            },
            {
                "Operation": "Repeated invoice-product rows combined",
                "Rows": cleaning_summary[
                    "repeated_invoice_product_rows_combined"
                ]
            },
            {
                "Operation": "Final cleaned records",
                "Rows": cleaning_summary["final_cleaned_records"]
            }
        ]
    )

    st.dataframe(
        cleaning_display,
        hide_index=True,
        width="stretch"
    )

    st.divider()

    st.subheader("Transaction Matrix")

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Transactions",
        f'{basket_summary["total_transactions"]:,}'
    )

    m2.metric(
        "Products",
        f'{basket_summary["unique_products"]:,}'
    )

    m3.metric(
        "Matrix Density",
        percentage(basket_summary["matrix_density"])
    )

    st.write(
        f'Matrix dimensions: '
        f'{basket_summary["matrix_shape"][0]:,} × '
        f'{basket_summary["matrix_shape"][1]:,}'
    )

    st.write(
        f'Average products per basket: '
        f'{basket_summary["average_items_per_transaction"]}'
    )

    st.divider()

    st.subheader("Missing Values in Original Dataset")

    missing_data = pd.DataFrame(
        list(quality_report["missing_values"].items()),
        columns=["Column", "Missing Values"]
    )

    fig = px.bar(
        missing_data.sort_values("Missing Values"),
        x="Missing Values",
        y="Column",
        orientation="h",
        text="Missing Values"
    )

    fig.update_layout(height=400)

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.info(
        "CustomerID is not required for invoice-based market basket "
        "analysis. Missing customer identifiers were therefore retained "
        "as missing metadata rather than used as a reason to remove "
        "otherwise valid transactions."
    )

    st.divider()

    st.subheader("Apriori Configuration")

    st.json(apriori_summary)

    st.caption(
        "Association indicates statistical co-occurrence, "
        "not causation."
    )


# ============================================================
# FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "MarketBasket AI | Growfinix Technology ML Internship"
)

st.sidebar.caption(
    "Retail Market Basket Analysis | Task 4"
)

st.sidebar.caption(
    "Built with Python, Pandas, Mlxtend and Streamlit"
)
