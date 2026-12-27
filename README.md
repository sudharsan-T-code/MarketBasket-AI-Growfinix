# MarketBasket AI
### Retail Market Basket Analysis & Intelligent Product Recommendation System

An interactive retail analytics platform that discovers purchasing patterns, identifies product associations, and generates product recommendations using the Apriori algorithm.

Developed for the Growfinix Technology Machine Learning Internship – Task 4.

## Project Highlights

- Retail transaction data auditing and cleaning.
- Transaction basket generation and sparse one-hot encoding.
- Apriori frequent itemset mining.
- Association rule generation.
- Support, Confidence and Lift analysis.
- Intelligent product recommendation engine.
- Interactive Streamlit dashboard.
- Product-level insights and business analytics.
- CSV downloads and interactive visualizations.

## Technology Stack

| Category | Technology |
|---|---|
| Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Association Mining | Mlxtend |
| Scientific Computing | SciPy |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Dataset Processing | Openpyxl |
| Version Control | Git, GitHub |

## Dataset

**UCI Online Retail Dataset**

Source: https://archive.ics.uci.edu/dataset/352/online+retail

Download: https://archive.ics.uci.edu/static/public/352/online+retail.zip

The dataset contains 541,909 retail transaction records from December 2010 to December 2011.

The dataset is licensed under CC BY 4.0. The original dataset is excluded from this repository. Download and extract `Online Retail.xlsx` into `data/raw/` before running the complete processing pipeline.

## Data Preprocessing Results

| Metric | Result |
|---|---:|
| Original records | 541,909 |
| Exact duplicates removed | 5,268 |
| Cancelled invoice rows removed | 9,251 |
| Invalid quantity rows removed | 1,336 |
| Invalid price rows removed | 1,176 |
| Repeated invoice-product rows combined | 5,276 |
| Final cleaned records | 519,602 |
| Unique transactions | 19,960 |
| Unique products | 3,922 |

CustomerIDs were not required for invoice-based basket construction, so missing customer identifiers were retained as missing metadata.

## Apriori Algorithm

### Configuration

| Parameter | Value |
|---|---:|
| Minimum support | 1% |
| Minimum confidence | 30% |
| Maximum itemset length | 3 |
| Positive association filter | Lift > 1 |

### Results

| Metric | Result |
|---|---:|
| Products after support filtering | 815 |
| Frequent itemsets | 2,001 |
| Single-item itemsets | 815 |
| Frequent pairs | 917 |
| Frequent triplets | 269 |
| Association rules | 1,767 |
| Positive-lift rules | 1,767 |
| Highest lift | 79.5188 |

### Example Association

**HERB MARKER ROSEMARY + HERB MARKER PARSLEY → HERB MARKER THYME**

| Metric | Value |
|---|---:|
| Support | 1.017% |
| Confidence | 94.42% |
| Lift | 79.52 |

These values describe statistical purchasing associations, not causal relationships.

## Product Recommendation Engine

The recommendation engine uses association rules to suggest products based on a selected shopping basket.

Example input:

- JUMBO BAG RED RETROSPOT
- WHITE HANGING HEART T-LIGHT HOLDER

Example recommendations:

| Recommended Product | Confidence | Lift |
|---|---:|---:|
| JUMBO BAG PINK POLKADOT | 39.49% | 6.47 |
| JUMBO STORAGE BAG SUKI | 34.66% | 5.84 |
| JUMBO SHOPPER VINTAGE RED PAISLEY | 32.55% | 5.53 |

Recommendations include the matched antecedent to explain the association behind each result.

## Streamlit Dashboard

The application contains five sections:

1. **Overview:** KPIs, popular products, basket-size distribution and leading associations.
2. **Product Recommendations:** Interactive product selection and recommendations.
3. **Association Rules:** Filters for Support, Confidence and Lift.
4. **Product Insights:** Individual product analysis and related purchasing patterns.
5. **Data Quality:** Cleaning reports, missing values and transaction matrix statistics.

## Project Structure

```text
Growfinix-Task-4-Market-Basket-Analysis/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── basket_transactions.csv
│       └── product_catalog.csv
│
├── src/
│   ├── 01_data_audit.py
│   ├── 02_clean_transactions.py
│   ├── 03_build_baskets.py
│   ├── 04_apriori_mining.py
│   └── 05_recommendation_engine.py
│
├── results/
│   ├── figures/
│   ├── data_quality_report.json
│   ├── cleaning_summary.json
│   ├── basket_summary.json
│   ├── apriori_summary.json
│   ├── frequent_itemsets.csv
│   ├── association_rules.csv
│   ├── positive_association_rules.csv
│   ├── top_25_association_rules.csv
│   ├── top_20_products.csv
│   └── recommendations.csv
│
└── screenshots/
```
## Installation and Execution

### Prerequisites
- Python 3.12
- Git
- Internet connection

### 1. Clone the repository

```bash
git clone https://github.com/sudharsan-T-code/MarketBasket-AI-Growfinix.git
cd MarketBasket-AI-Growfinix
```

### 2. Create a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Download the dataset

Download and extract the UCI Online Retail dataset into:

`data/raw/Online Retail.xlsx`

### 5. Execute the processing pipeline

```powershell
python src\01_data_audit.py
python src\02_clean_transactions.py
python src\03_build_baskets.py
python src\04_apriori_mining.py
```

### 6. Run the recommendation engine

```powershell
python src\05_recommendation_engine.py --demo
```

### 7. Launch the dashboard

```powershell
streamlit run app.py
```

Open http://localhost:8501.

## Developer

**Sudharsan Thirumurugan**

- GitHub: https://github.com/sudharsan-T-code
- LinkedIn: https://linkedin.com/in/sudharsan-t-43842437b

## Internship

Growfinix Technology – One Month Machine Learning Internship.

**Task 4: Retail Market Basket Analysis**

## Dataset Attribution

UCI Machine Learning Repository – Online Retail Dataset.

License: Creative Commons Attribution 4.0 International (CC BY 4.0).


## Application Screenshots

### Dashboard Captures

![Dashboard 1](screenshots/dashboard-01.png)

![Dashboard 2](screenshots/dashboard-02.png)

![Dashboard 3](screenshots/dashboard-03.png)

![Dashboard 4](screenshots/dashboard-04.png)

![Dashboard 5](screenshots/dashboard-05.png)

![Dashboard 6](screenshots/dashboard-06.png)


