"""Random Forest demand forecasting pipeline, chronological evaluation, and model persistence."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from utils.preprocessing import (
    ML_CATEGORICAL_FEATURES,
    ML_FEATURE_COLUMNS,
    ML_NUMERIC_FEATURES,
    TARGET_COLUMN,
    prepare_ml_dataset,
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.pkl"


def _compute_dataset_signature(df: pd.DataFrame) -> str:
    """Create a lightweight fingerprint for the active dataset to detect uploads/changes."""
    sig_str = (
        f"{len(df)}|{df['Date'].min()}|{df['Date'].max()}|"
        f"{df['Units_Sold'].sum():.2f}|{df['Revenue'].sum():.2f}"
    )
    return hashlib.md5(sig_str.encode("utf-8")).hexdigest()


def _build_rf_pipeline(random_state: int = 42) -> Pipeline:
    """Build a leakage-free Scikit-learn preprocessing + RandomForestRegressor pipeline."""
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ML_NUMERIC_FEATURES),
            ("cat", categorical_transformer, ML_CATEGORICAL_FEATURES),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", model)])


def compute_forecast_accuracy_pct(y_true: Any, y_pred: Any) -> float:
    """Compute volume-weighted forecast accuracy percentage (100% - WAPE)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    total_actual = float(np.sum(np.abs(y_true_arr)))
    if total_actual <= 0:
        return 0.0
    wape = float(np.sum(np.abs(y_true_arr - y_pred_arr))) / total_actual
    return float(max(0.0, 100.0 * (1.0 - wape)))


def train_and_evaluate_model(
    df: pd.DataFrame,
    test_ratio: float = 0.20,
    random_state: int = 42,
    save_path: Path = MODEL_PATH,
) -> Dict[str, Any]:
    """
    Train a Random Forest Regressor using a chronological train/test split
    (earlier dates for training, later dates for testing) and save via Joblib.
    """
    model_df = prepare_ml_dataset(df)
    unique_dates = np.sort(model_df["Date"].unique())

    if len(unique_dates) < 5:
        raise ValueError(
            "At least 5 distinct dates are required to perform a chronological train/test split."
        )

    split_idx = max(1, min(len(unique_dates) - 1, int(round(len(unique_dates) * (1.0 - test_ratio)))))
    split_date = pd.Timestamp(unique_dates[split_idx])

    train_df = model_df[model_df["Date"] < split_date].copy()
    test_df = model_df[model_df["Date"] >= split_date].copy()

    X_train = train_df[ML_FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].astype(float)
    X_test = test_df[ML_FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].astype(float)

    pipeline = _build_rf_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    y_pred_test = np.clip(pipeline.predict(X_test), 0.0, None)

    mae = float(mean_absolute_error(y_test, y_pred_test))
    mse = float(mean_squared_error(y_test, y_pred_test))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred_test)) if len(y_test) > 1 else 0.0
    forecast_acc_pct = compute_forecast_accuracy_pct(y_test, y_pred_test)

    # Simple baseline: training-period historical mean per (Store_ID, Product_ID)
    train_means = (
        train_df.groupby(["Store_ID", "Product_ID"])[TARGET_COLUMN]
        .mean()
        .to_dict()
    )
    global_train_mean = float(y_train.mean())
    baseline_preds = np.array(
        [
            train_means.get((row.Store_ID, row.Product_ID), global_train_mean)
            for row in test_df.itertuples(index=False)
        ],
        dtype=float,
    )
    baseline_mae = float(mean_absolute_error(y_test, baseline_preds))
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_preds)))
    baseline_r2 = float(r2_score(y_test, baseline_preds)) if len(y_test) > 1 else 0.0
    baseline_acc_pct = compute_forecast_accuracy_pct(y_test, baseline_preds)

    test_results_df = test_df[
        ["Date", "Store_ID", "Product_ID", "Product_Name", "Category", TARGET_COLUMN]
    ].copy()
    test_results_df = test_results_df.rename(columns={TARGET_COLUMN: "Actual_Units_Sold"})
    test_results_df["Predicted_Units_Sold"] = np.round(y_pred_test, 2)
    test_results_df["Baseline_Predicted"] = np.round(baseline_preds, 2)
    test_results_df["Residual"] = (
        test_results_df["Actual_Units_Sold"] - test_results_df["Predicted_Units_Sold"]
    )

    bundle: Dict[str, Any] = {
        "pipeline": pipeline,
        "dataset_signature": _compute_dataset_signature(df),
        "feature_columns": ML_FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "random_state": random_state,
        "split_info": {
            "train_start": pd.Timestamp(train_df["Date"].min()),
            "train_end": pd.Timestamp(train_df["Date"].max()),
            "test_start": pd.Timestamp(test_df["Date"].min()),
            "test_end": pd.Timestamp(test_df["Date"].max()),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_days": int(train_df["Date"].nunique()),
            "test_days": int(test_df["Date"].nunique()),
        },
        "metrics": {
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
            "forecast_accuracy_pct": forecast_acc_pct,
        },
        "baseline_metrics": {
            "mae": baseline_mae,
            "rmse": baseline_rmse,
            "r2": baseline_r2,
            "forecast_accuracy_pct": baseline_acc_pct,
        },
        "test_results_df": test_results_df,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, save_path)
    return bundle


def get_or_train_model(
    df: pd.DataFrame,
    force_retrain: bool = False,
    model_path: Path = MODEL_PATH,
) -> Dict[str, Any]:
    """Load saved Joblib model if it matches the active dataset, else train & persist."""
    current_sig = _compute_dataset_signature(df)
    if not force_retrain and model_path.exists():
        try:
            loaded = joblib.load(model_path)
            if isinstance(loaded, dict) and loaded.get("dataset_signature") == current_sig:
                return loaded
        except Exception:
            pass

    return train_and_evaluate_model(df, save_path=model_path)


def _estimate_baseline_price(series_df: pd.DataFrame) -> float:
    """Use median regular (non-discounted) price for baseline future feature rows."""
    regular = series_df.loc[series_df["Discount_Percent"] == 0, "Unit_Price"].dropna()
    if not regular.empty:
        return float(regular.median())
    all_prices = series_df["Unit_Price"].dropna()
    return float(all_prices.median()) if not all_prices.empty else 0.0


def generate_product_store_forecast(
    df: pd.DataFrame,
    pipeline: Pipeline,
    product_name: str,
    store_id: str,
    horizon_days: int = 7,
) -> Dict[str, Any]:
    """
    Generate daily demand predictions for a single (Product_Name, Store_ID) pair
    over the selected forecast period beyond the last observed date.
    """
    pair_df = (
        df[(df["Product_Name"] == product_name) & (df["Store_ID"] == store_id)]
        .sort_values("Date")
        .copy()
    )
    if pair_df.empty:
        raise ValueError(
            f"No historical records found for Product '{product_name}' in Store '{store_id}'."
        )

    product_id = str(pair_df["Product_ID"].iloc[0])
    category = str(pair_df["Category"].iloc[0])
    hist_avg_daily = float(pair_df["Units_Sold"].mean())
    base_price = _estimate_baseline_price(pair_df)

    last_date = pd.Timestamp(pair_df["Date"].max())
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=int(horizon_days),
        freq="D",
    )

    future_rows = pd.DataFrame(
        {
            "Date": future_dates,
            "Unit_Price": base_price,
            "Discount_Percent": 0.0,
            "Promotion": 0,
            "Holiday_Flag": 0,
            "Day_Of_Week": future_dates.day_name(),
            "Month": future_dates.month.astype(int),
            "Store_ID": store_id,
            "Product_ID": product_id,
        }
    )

    preds = np.clip(pipeline.predict(future_rows[ML_FEATURE_COLUMNS]), 0.0, None)
    future_rows["Predicted_Units_Sold"] = np.round(preds, 2)

    historical_series = pair_df[["Date", "Units_Sold"]].rename(
        columns={"Units_Sold": "Actual_Units_Sold"}
    )

    return {
        "product_id": product_id,
        "product_name": product_name,
        "category": category,
        "store_id": store_id,
        "horizon_days": int(horizon_days),
        "base_price_assumed": base_price,
        "historical_avg_daily": hist_avg_daily,
        "total_predicted_units": float(future_rows["Predicted_Units_Sold"].sum()),
        "avg_predicted_daily": float(future_rows["Predicted_Units_Sold"].mean()),
        "historical_df": historical_series.reset_index(drop=True),
        "forecast_df": future_rows[["Date", "Predicted_Units_Sold"]].reset_index(drop=True),
    }


def forecast_all_store_products(
    df: pd.DataFrame,
    pipeline: Pipeline,
    horizon_days: int = 7,
    stores: Optional[List[str]] = None,
    products: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Generate aggregated forecast demand across all (Store_ID, Product_ID) combinations
    for the Stock Planning & Replenishment section.
    """
    work_df = df.copy()
    if stores:
        work_df = work_df[work_df["Store_ID"].isin(stores)]
    if products:
        work_df = work_df[work_df["Product_Name"].isin(products)]

    if work_df.empty:
        return pd.DataFrame(
            columns=[
                "Product_ID",
                "Product_Name",
                "Category",
                "Store_ID",
                "Predicted Demand",
            ]
        )

    pairs = (
        work_df.groupby(["Store_ID", "Product_ID", "Product_Name", "Category"], as_index=False)
        .apply(
            lambda g: pd.Series({"Base_Price": _estimate_baseline_price(g)}),
            include_groups=False,
        )
        .reset_index(drop=True)
    )

    last_date = pd.Timestamp(df["Date"].max())
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=int(horizon_days),
        freq="D",
    )

    # Cross-join pairs with future dates in a clean vectorized DataFrame
    future_cal = pd.DataFrame(
        {
            "Date": future_dates,
            "Discount_Percent": 0.0,
            "Promotion": 0,
            "Holiday_Flag": 0,
            "Day_Of_Week": future_dates.day_name(),
            "Month": future_dates.month.astype(int),
        }
    )

    pairs["_key"] = 1
    future_cal["_key"] = 1
    batch = pairs.merge(future_cal, on="_key").drop(columns=["_key"])
    batch = batch.rename(columns={"Base_Price": "Unit_Price"})

    preds = np.clip(pipeline.predict(batch[ML_FEATURE_COLUMNS]), 0.0, None)
    batch["Predicted_Daily"] = preds

    aggregated = (
        batch.groupby(["Product_ID", "Product_Name", "Category", "Store_ID"], as_index=False)[
            "Predicted_Daily"
        ]
        .sum()
        .rename(columns={"Predicted_Daily": "Predicted Demand"})
    )
    aggregated["Predicted Demand"] = aggregated["Predicted Demand"].round(0).astype(int)
    return aggregated.reset_index(drop=True)
