# StockSense — Retail Demand & Stock Prediction

A clean, three-page Python and Streamlit business analytics, statistical testing, machine learning demand forecasting, and stock replenishment application built around retail store-product sales data.

---

## Project Overview

This application dynamically analyzes retail sales performance, evaluates descriptive and inferential statistics, trains a chronological **Random Forest Regressor** to forecast product demand, and calculates store-product stock replenishment quantities using snapshot inventory levels.

All KPIs, charts, hypothesis tests, evaluation metrics, demand forecasts, and stock recommendations are computed directly from the active dataset (either the included CSV or a user-uploaded CSV/Excel file matching the required schema).

---

## Features (Three Streamlined Pages)

1. **Overview Dashboard** (`pages/1_Overview_Dashboard.py`)
   - Interactive **Date Range**, **Store**, and **Product Category** filters with a **Reset Filters** button.
   - Six KPI cards: Total Revenue, Total Units Sold, Average Revenue, Average Daily Demand (avg units per record), Total Products, and Total Stores.
   - Four interactive Plotly charts: Daily Sales Revenue Trend, Daily Units Sold Trend, Revenue by Product Category, and Top 10 Selling Products.
   - Stock Overview KPIs (`Total Stock On Hand`, `Products with Low Stock`), highlighted stock table, explicit snapshot & coverage rule (`< 2.5` days cover), and three dynamically calculated Business Insights.

2. **Sales Insights & Testing** (`pages/2_Sales_Insights_Testing.py`)
   - Filters for **Date Range**, **Store_ID**, **Category**, and **Product_Name** plus **Reset Filters**, with zero repeated charts from Page 1.
   - Four unique KPI cards: Average Unit Price, Average Discount, Promo Demand Lift, and Records Analyzed.
   - **Tab 1 — Sales Patterns & Summary**: Monthly Revenue Trend, Store Performance, Record-Level Revenue Distribution, Promotion vs Non-Promotion comparison (separate scales), Descriptive Statistics tables (`Revenue` & `Units_Sold`), and annotated Pearson Correlation Heatmap (`-1` to `+1`).
   - **Tab 2 — Hypothesis Testing (`Alpha = 0.05`)**: Welch's Independent Samples T-Test (Promotion vs Non-Promotion), One-Way ANOVA (Category demand with 95% CIs), Pearson Correlation (Discount vs Demand with linear trend line), and Overall Test Summary table.

3. **Demand Prediction & Stock Planning** (`pages/3_Demand_Stock_Planning.py`)
   - **Tab 1 — Forecast**: Select Product, Store, and Forecast Period (`7 days`, `14 days`, `30 days`) and click **Predict Demand** to view Prediction KPIs and the **Product Demand Forecast** chart (solid blue historical actuals, dashed orange forecast, vertical divider).
   - **Tab 2 — Model Accuracy**: Chronological train/test evaluation (**no future leakage**), **MAE**, **MSE**, **RMSE**, **R² Score**, store-product mean baseline comparison, held-out Actual vs Predicted line chart, and Actual vs Predicted scatter plot with diagonal reference line.
   - **Tab 3 — Stock Order**: Stock Planning KPIs, store filter, color-coded Replenishment Table (`Sufficient Stock`, `Low Stock`, `Replenishment Required`), Top-10 Stock Comparison horizontal grouped bar chart, and three dynamic Business Recommendation cards.

---

## Technologies Used

- **Python** (3.12+)
- **Streamlit** — Multi-page web application framework (`st.navigation` / `st.Page`)
- **Pandas & NumPy** — Data loading, validation, aggregation, and numerical computation
- **Plotly** — Interactive charts, heatmaps, box plots, and hover tooltips
- **Scikit-learn & Joblib** — Random Forest Regression pipeline (`OneHotEncoder`, `SimpleImputer`, `RandomForestRegressor`) and model persistence
- **SciPy** — Welch's t-test, One-Way ANOVA, and Pearson correlation tests

---

## Project Folder Structure

```text
retail_demand_stock_prediction/
│
├── app.py
├── requirements.txt
├── README.md
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   └── retail_demand_stock_dataset.csv
│
├── pages/
│   ├── 1_Overview_Dashboard.py
│   ├── 2_Sales_Insights_Testing.py
│   └── 3_Demand_Stock_Planning.py
│
├── utils/
│   ├── __init__.py
│   ├── analytics.py
│   ├── data_loader.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── statistical_tests.py
│   ├── stock_planning.py
│   └── ui_styles.py
│
└── models/
    └── model.pkl
```

---

## Installation & Running Instructions

1. Navigate to the project folder:
   ```bash
   cd retail_demand_stock_prediction
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit website:
   ```bash
   streamlit run app.py
   ```
