# Project Plan — Retail Product Demand & Stock Prediction

## 1. Project vision

Build an interactive retail analytics and prediction dashboard that helps users understand historical product sales, estimate future demand, and make informed stock-planning decisions.

The application will allow users to inspect retail sales data, compare product performance, explore demand patterns, train and evaluate a machine-learning model, and view demand predictions with stock-planning indicators.

**Project type:** Retail data analysis, machine-learning regression, and inventory decision support.

**Primary goal:** Predict product demand for a selected future period using historical sales and relevant available features, then present an estimated stock requirement to support inventory planning.

**Not the goal:** Guaranteeing exact future sales, automatically placing purchase orders, or replacing business judgement. Predictions are estimates and depend on the quality and coverage of the dataset.

## 2. Reference design and dashboard direction

Create a clean, professional dashboard with:

- A dark sidebar containing the project name and page navigation.
- A light, uncluttered main workspace.
- A clear page title and short explanatory subtitle.
- Filter controls for date range, product, category, and store/location when those fields exist.
- KPI cards for sales, units sold, predicted demand, and stock-related indicators when supported by the data.
- Interactive Plotly charts with legends, tooltips, readable labels, and units.
- Consistent colours for historical sales, predicted demand, and stock indicators.
- Responsive layouts that remain usable on smaller screens.

Do not hardcode example sales, forecasts, product rankings, or stock quantities as if they were real results. All displayed values must be calculated from the supplied dataset or clearly marked as illustrative examples.

## 3. Technology stack

- Python — main programming language.
- Streamlit — interactive dashboard and navigation.
- Pandas — data loading, cleaning, grouping, and feature preparation.
- NumPy — numerical operations.
- Scikit-learn — machine-learning model training, preprocessing, and evaluation.
- Plotly — interactive charts.
- OpenPyXL — Excel file support.
- Joblib — saving and loading the trained model.

Use the dependencies listed in `requirements.txt`. Keep the implementation beginner-friendly, modular, and documented.

## 4. Dataset-first rule (important)

Before building charts, training a model, or showing predictions, inspect the actual dataset supplied for the project.

Report:

- File name and format.
- Column names and data types.
- Date range and number of records.
- Number of unique products, stores, and categories, if present.
- Whether sales quantity, selling price, revenue, inventory/stock, promotions, holidays, or other useful features are present.
- Missing values, duplicate records, invalid dates, and suspicious values.
- Whether the data is sufficiently complete to support the intended prediction task.

### Core fields

The dataset ideally contains:

| Field | Purpose |
|---|---|
| Date | Identify the time period for sales and forecasting |
| Product ID or Product Name | Identify the product whose demand is being analysed |
| Units Sold / Sales Quantity | Target variable for demand prediction |
| Store ID / Location | Optional store-level demand analysis |
| Category | Optional product-category analysis |

### Optional fields

Use these only when they actually exist in the dataset:

- Current stock / inventory level
- Unit price or selling price
- Revenue / sales amount
- Discount or promotion indicator
- Supplier or lead time
- Reorder level
- Holiday or festival indicator
- Day of week, month, quarter, or season
- Store location or region
- Product category or brand

Map the dataset's actual column names to standard internal fields. If a required field is missing or ambiguous, explain the issue rather than inventing it.

If the dataset has separate sales and inventory files, inspect their keys and date coverage before joining. Avoid joins that duplicate sales records or inflate quantities.

If no historical sales quantity or equivalent demand target is available, do not train a demand-prediction model. Explain what data is needed.

## 5. Application navigation and pages

### Page 1 — Overview / Dashboard

Purpose: Provide a quick summary of retail performance and the selected data period.

Controls:
- Date range selector.
- Product and category filters, if available.
- Store/location filter, if available.
- Reset-filters option.

KPIs, calculated from the filtered data:
- Total units sold.
- Total sales revenue, if price/revenue data exists.
- Number of products represented.
- Average daily or weekly demand, based on the dataset's time granularity.
- Latest stock level or low-stock count, only if inventory data exists.

Charts and sections:
1. **Sales Trend:** units sold over time.
2. **Product Performance:** top products by units sold.
3. **Category Performance:** sales by category, if category exists.
4. **Demand Pattern:** demand by weekday, month, or season where dates support it.
5. **Revenue Trend:** only if revenue or valid price data exists.
6. **Key Insights:** short statements calculated from the filtered data.

### Page 2 — Product Analysis

Purpose: Understand the demand and sales behaviour of individual products.

Show:
- Product selector.
- Units sold over time.
- Average demand for the selected product.
- Highest and lowest observed sales periods.
- Product comparison chart.
- Category comparison, if category is available.
- A table of the selected product's historical records.

Comparisons must use consistent date ranges and units. If a product has incomplete records, make the limitation visible.

### Page 3 — Demand Prediction

Purpose: Train and use a machine-learning model to estimate future product demand.

Include:
- Target variable selection or clear identification of the sales-quantity field.
- Forecast horizon selection, such as the number of days or weeks ahead, within the limits supported by the dataset.
- Product/store filters when supported.
- Model selection and training status.
- Predicted demand table and chart.
- Historical demand alongside predicted demand.
- Clear indication of the prediction period and units.

Start with a simple baseline, such as the historical average or previous-period demand, then compare it with a suitable regression model such as Random Forest Regressor.

Only use features that would be known at the time a prediction is made. Do not use future sales values or other information that would cause data leakage.

If the dataset is time-based, split training and test data chronologically. Do not randomly shuffle time-series observations for the final evaluation.

### Page 4 — Stock Planning

Purpose: Translate predicted demand into understandable stock-planning information.

Show the following only when the required data is available:
- Current stock level.
- Predicted demand for the selected planning period.
- Estimated stock remaining or stock gap.
- Low-stock or potential stockout warning.
- Suggested replenishment quantity.
- Product-wise stock planning table.

A basic stock-gap calculation may be used:

`Estimated stock gap = Predicted demand - Available stock`

A simple suggested quantity may be calculated as:

`Suggested replenishment = max(0, Predicted demand + Safety stock - Available stock)`

Safety stock must be an explicitly configured assumption or calculated from a documented method. Do not invent supplier lead times, current stock, or safety-stock values.

If inventory information is not present, show demand predictions only and explain that stock recommendations require current inventory and, ideally, lead-time information.

### Page 5 — Model Evaluation

Purpose: Explain how well the model performs on unseen historical data.

Include:
- Baseline model performance.
- Selected machine-learning model and its parameters.
- Actual versus predicted demand chart.
- Residual/error visualisation where useful.
- Evaluation metrics such as MAE, RMSE, and R².
- A short explanation of what each metric means.
- Evaluation period and number of test records.

Compare models on the same chronological test period. Do not describe a model as accurate based only on training performance. Explain that performance on historical test data does not guarantee future accuracy.

### Page 6 — Data Explorer

Purpose: Make the dataset and data preparation transparent.

Include:
- Dataset preview.
- Filterable data table.
- Column names and data types.
- Missing-value counts.
- Duplicate-record summary.
- Row counts before and after cleaning.
- Date range and product/store coverage.
- Download filtered records as CSV.

### Page 7 — About

Include:
- Project purpose and intended users.
- Dataset source and date accessed, if supplied.
- Definitions of sales quantity, demand, revenue, and stock fields.
- Data-cleaning approach.
- Model and evaluation methods.
- Assumptions and limitations.
- A note that model predictions are estimates, not guaranteed outcomes.

## 6. Machine-learning and calculation rules

### Prediction target

Use historical units sold (or the dataset's equivalent demand quantity) as the target. Confirm the meaning and unit of the target column before modelling.

### Feature preparation

Possible features, only when supported by the dataset:

- Product and store identifiers.
- Day, week, month, and year derived from the date.
- Day of week and season.
- Previous-period sales (lag features).
- Rolling average demand.
- Price and discount.
- Promotion and holiday indicators.

Lag and rolling features must be created separately within each product/store series where applicable. Ensure that they use past observations only.

### Baseline

Create a simple baseline prediction, such as a historical mean or previous-period demand. Use it as a reference point for evaluating whether the machine-learning model adds value.

### Model

Start with a Scikit-learn Random Forest Regressor as a practical regression model. Keep preprocessing and model training in a reproducible pipeline where appropriate.

The model choice can be revised after inspecting the dataset size, feature types, and time structure.

### Train/test split

For time-based data, train on earlier records and test on later records. Document the split dates. Avoid leakage from future observations into training features.

### Evaluation metrics

Calculate:
- MAE (Mean Absolute Error).
- RMSE (Root Mean Squared Error).
- R² (coefficient of determination), where meaningful.

Explain that MAE and RMSE are measured in the target's units. R² can be negative on test data and should not be treated as a percentage accuracy score.

### Stock planning

Only calculate stock recommendations if reliable current-stock data is supplied. If lead time and safety-stock information are absent, clearly label any user-entered assumptions and do not present them as dataset facts.

## 7. Data cleaning and validation

Create reusable functions in separate modules.

1. Accept CSV and Excel input.
2. Validate file extension and report read errors clearly.
3. Standardise column names internally.
4. Parse dates safely and report invalid date rows.
5. Convert sales, price, and stock columns to numeric values safely.
6. Handle missing values without automatically replacing missing sales or stock with zero.
7. Identify duplicate records using the available business keys.
8. Investigate duplicates before aggregation; do not arbitrarily keep the first row.
9. Flag negative quantities, impossible values, and suspicious records for review.
10. Check whether each product/store has enough historical observations for modelling.
11. Preserve the original uploaded data and create a cleaned working copy.
12. Display row counts and data-quality results.
13. Ensure charts, features, and model training use valid observations.
14. Document every transformation so the process is reproducible.

Do not assume that every product or store has a record for every date.

## 8. Visual and interaction requirements

- Use consistent colours for historical demand, predicted demand, and stock indicators.
- Give every chart a clear title, axis labels, and units.
- Include legends and hover tooltips where useful.
- Keep KPI cards consistent in size and style.
- Make filters update relevant charts, tables, and metrics.
- Show clear empty-state messages when no records match the filters.
- Display prediction horizon and evaluation period clearly.
- Distinguish actual historical values from model predictions.
- Avoid clutter and decorative charts that do not communicate useful information.
- Use responsive Streamlit columns and readable navigation.
- Do not show unsupported stock or revenue metrics when their source fields are absent.

## 9. Suggested folder structure

```text
retail-product-demand-stock-prediction/
|
├── app.py
├── requirements.txt
├── plan.md
├── README.md
|
├── data/
│   └── .gitkeep
|
├── models/
│   └── .gitkeep
|
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── exploratory_analysis.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── predict_demand.py
│   ├── stock_planning.py
│   └── visualizations.py
|
└── assets/
    └── .gitkeep
```

Keep datasets and trained model files local unless they are approved for sharing. Do not publish private business data to a public repository.

## 10. Implementation phases

### Phase 1 — Inspect the dataset
- Read the supplied sales and inventory datasets.
- Identify columns, meanings, units, date range, products, and stores.
- Check missing values, duplicates, and data quality.
- Confirm whether the data supports demand prediction and stock planning.

### Phase 2 — Prepare the data
- Build CSV/Excel loading functions.
- Build column mapping and validation.
- Clean dates and numeric fields.
- Resolve duplicate records using appropriate business keys.
- Create a consistent data structure for analysis.

### Phase 3 — Perform exploratory data analysis
- Analyse overall sales and product performance.
- Examine daily, weekly, and monthly demand patterns.
- Identify high-demand and low-demand products.
- Visualise trends and possible seasonality where enough data exists.

### Phase 4 — Build model features and baseline
- Define the prediction target and forecast horizon.
- Create date, product, and other valid features.
- Create lag and rolling features using past data only.
- Establish a simple baseline model.
- Split data chronologically for evaluation.

### Phase 5 — Train and evaluate the model
- Train a Random Forest Regressor or another justified regression model.
- Compare model performance with the baseline.
- Calculate MAE, RMSE, and R² where meaningful.
- Inspect actual-versus-predicted results and errors.
- Save the selected model and preprocessing steps with Joblib.

### Phase 6 — Build the dashboard
- Implement Streamlit navigation and filters.
- Build Overview and Product Analysis pages.
- Add Demand Prediction and Model Evaluation pages.
- Add Stock Planning only when inventory inputs support it.
- Add Data Explorer and About pages.
- Connect filters to all relevant metrics, charts, and tables.

### Phase 7 — Validate and test
- Compare calculations against manual checks.
- Test missing values, duplicates, and invalid dates.
- Test products with short or incomplete histories.
- Check for data leakage in features and time splits.
- Test prediction output and model loading.
- Test cases with and without inventory fields.
- Test CSV/Excel upload and CSV download.
- Confirm that all charts and stock calculations use real data or clearly labelled assumptions.

### Phase 8 — Document and deliver
- Write README installation and run instructions.
- Explain dataset fields and sources.
- Document cleaning, feature engineering, model, and metrics.
- List assumptions and limitations.
- Add screenshots of the working application.
- Summarise results using actual model evaluation outputs.

## 11. Acceptance criteria

The project is ready when:

- It runs locally using the README instructions.
- The actual supplied retail dataset is loaded and inspected.
- Data-quality issues are reported transparently.
- Historical sales charts and product analysis work correctly.
- The demand target and prediction horizon are clearly defined.
- The model is evaluated on a chronological holdout period when the data is time-based.
- Model performance is compared with a baseline.
- Predictions are clearly distinguished from actual sales.
- No future information leaks into model features.
- Stock recommendations appear only when required inventory inputs are available.
- All displayed values are calculated from the data or labelled assumptions.
- Users can inspect and export filtered records.
- The dashboard provides clear limitations and understandable results.

## 12. Run instructions

From the project root:

```bash
# Create a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# Install dependencies
python -m pip install -r requirements.txt

# Start the dashboard
streamlit run app.py
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\\Scripts\\activate.bat
```

## 13. Instructions for the AI coding assistant

Build the application described in this plan using the actual retail dataset supplied by the project owner.

Start by inspecting the dataset. Before implementation, report its columns, meanings, units, date range, product/store coverage, and data-quality issues.

Then create the project structure and implement the application using Streamlit, Pandas, NumPy, Scikit-learn, and Plotly.

Do not hardcode example sales, stock quantities, forecasts, product rankings, or model scores. Do not invent inventory levels, supplier lead times, promotions, or other unavailable fields. Implement stock-planning calculations only when the necessary data is present or when assumptions are explicitly entered and labelled.

Use a chronological evaluation strategy for time-based demand data, compare the model with a baseline, and prevent future-data leakage. Make the result a working, responsive dashboard with clear source code, `requirements.txt`, `README.md`, and run instructions.
