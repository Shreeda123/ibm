"""Filtering helpers and leakage-free machine-learning feature preparation."""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional, Tuple

import pandas as pd

ML_NUMERIC_FEATURES = [
    "Unit_Price",
    "Discount_Percent",
    "Promotion",
    "Holiday_Flag",
    "Month",
]

ML_CATEGORICAL_FEATURES = [
    "Day_Of_Week",
    "Store_ID",
    "Product_ID",
]

ML_FEATURE_COLUMNS = ML_NUMERIC_FEATURES + ML_CATEGORICAL_FEATURES
TARGET_COLUMN = "Units_Sold"


def get_filter_options(df: pd.DataFrame) -> Dict[str, object]:
    """Extract sorted filter bounds and unique option lists from the dataset."""
    return {
        "min_date": df["Date"].min().date(),
        "max_date": df["Date"].max().date(),
        "stores": sorted(df["Store_ID"].dropna().unique().tolist()),
        "categories": sorted(df["Category"].dropna().unique().tolist()),
        "products": sorted(df["Product_Name"].dropna().unique().tolist()),
    }


def apply_filters(
    df: pd.DataFrame,
    date_range: Optional[Tuple[date, date]] = None,
    stores: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    products: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter the dataset by date range, Store_ID, Category, and Product_Name."""
    filtered = df.copy()

    if date_range is not None and len(date_range) == 2:
        start_dt = pd.Timestamp(date_range[0])
        end_dt = pd.Timestamp(date_range[1])
        filtered = filtered[(filtered["Date"] >= start_dt) & (filtered["Date"] <= end_dt)]

    if stores:
        filtered = filtered[filtered["Store_ID"].isin(stores)]

    if categories:
        filtered = filtered[filtered["Category"].isin(categories)]

    if products:
        filtered = filtered[filtered["Product_Name"].isin(products)]

    return filtered.reset_index(drop=True)


def prepare_ml_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare chronologically ordered modeling dataset using only non-leaking features
    known at prediction time.
    """
    required = ["Date"] + ML_FEATURE_COLUMNS + [TARGET_COLUMN, "Product_Name", "Category"]
    model_df = df[required].copy()
    model_df = model_df.dropna(subset=["Date", TARGET_COLUMN]).copy()
    model_df = model_df.sort_values(["Date", "Store_ID", "Product_ID"]).reset_index(drop=True)
    return model_df
