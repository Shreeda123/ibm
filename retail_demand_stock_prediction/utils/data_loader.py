"""Data loading, schema validation, and dataset quality inspection."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "retail_demand_stock_dataset.csv"
)

REQUIRED_COLUMNS = [
    "Date",
    "Store_ID",
    "Product_ID",
    "Product_Name",
    "Category",
    "Units_Sold",
    "Unit_Price",
    "Discount_Percent",
    "Promotion",
    "Holiday_Flag",
    "Day_Of_Week",
    "Month",
    "Stock_Received",
    "Stock_On_Hand",
    "Revenue",
]

NUMERIC_COLUMNS = [
    "Units_Sold",
    "Unit_Price",
    "Discount_Percent",
    "Promotion",
    "Holiday_Flag",
    "Month",
    "Stock_Received",
    "Stock_On_Hand",
    "Revenue",
]


class DatasetValidationError(ValueError):
    """Raised when an uploaded or default dataset fails structural validation."""


def _parse_dates_safely(date_series: pd.Series) -> pd.Series:
    """Parse date strings reliably without misinterpreting DD-MM-YYYY as MM-DD-YYYY."""
    if pd.api.types.is_datetime64_any_dtype(date_series):
        return pd.to_datetime(date_series, errors="coerce")

    as_str = date_series.astype(str).str.strip()
    # Try explicit DD-MM-YYYY first since the supplied retail dataset uses DD-MM-YYYY
    parsed = pd.to_datetime(as_str, format="%d-%m-%Y", errors="coerce")
    if parsed.isna().mean() > 0.25:
        # Fallback for ISO YYYY-MM-DD or other formats in custom uploads
        parsed_alt = pd.to_datetime(as_str, dayfirst=True, errors="coerce")
        if parsed_alt.notna().sum() > parsed.notna().sum():
            parsed = parsed_alt
    return parsed


def validate_and_clean_dataset(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate columns, parse dates/numbers, check duplicates & invalid values,
    and return a cleaned working copy alongside a quality summary dictionary.
    """
    if raw_df is None or raw_df.empty:
        raise DatasetValidationError("The dataset is empty. Please provide a valid CSV or Excel file.")

    # Strip accidental whitespace in column headers
    df = raw_df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}"
        )

    rows_before = len(df)

    # Clean string identifier columns
    for col in ["Store_ID", "Product_ID", "Product_Name", "Category", "Day_Of_Week"]:
        df[col] = df[col].astype(str).str.strip()

    # Parse dates safely
    df["Date"] = _parse_dates_safely(df["Date"])
    invalid_date_count = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"]).copy()

    # Convert numeric columns safely without silently inventing zeros for missing values
    invalid_numeric_counts: Dict[str, int] = {}
    for col in NUMERIC_COLUMNS:
        was_missing = df[col].isna()
        converted = pd.to_numeric(df[col], errors="coerce")
        newly_invalid = int((converted.isna() & ~was_missing).sum())
        if newly_invalid > 0:
            invalid_numeric_counts[col] = newly_invalid
        df[col] = converted

    # Check exact duplicates and business-key duplicates (Date, Store_ID, Product_ID)
    exact_duplicates = int(df.duplicated().sum())
    if exact_duplicates > 0:
        df = df.drop_duplicates().copy()

    key_duplicates = int(df.duplicated(subset=["Date", "Store_ID", "Product_ID"]).sum())

    # Flag negative or impossible values in key metrics
    negative_flags: Dict[str, int] = {}
    for col in ["Units_Sold", "Unit_Price", "Discount_Percent", "Stock_Received", "Stock_On_Hand", "Revenue"]:
        neg_cnt = int((df[col] < 0).sum())
        if neg_cnt > 0:
            negative_flags[col] = neg_cnt
            df.loc[df[col] < 0, col] = pd.NA

    # Drop rows missing core target/key fields if any
    missing_core = int(df[["Units_Sold", "Revenue", "Unit_Price"]].isna().any(axis=1).sum())
    df = df.dropna(subset=["Units_Sold", "Revenue", "Unit_Price"]).copy()

    # Ensure standard Month and Day_Of_Week values align with parsed Date
    df["Month"] = df["Date"].dt.month.astype(int)
    df["Day_Of_Week"] = df["Date"].dt.day_name()
    df["Promotion"] = df["Promotion"].fillna(0).astype(int)
    df["Holiday_Flag"] = df["Holiday_Flag"].fillna(0).astype(int)
    df["Promotion_Label"] = df["Promotion"].map({1: "Yes", 0: "No"}).fillna("No")

    # Sort chronologically for clean charts and time-series splitting
    df = df.sort_values(["Date", "Store_ID", "Product_ID"]).reset_index(drop=True)

    missing_by_col = {
        col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS if df[col].isna().sum() > 0
    }

    quality_report: Dict[str, Any] = {
        "rows_before_cleaning": rows_before,
        "rows_after_cleaning": len(df),
        "invalid_date_rows_dropped": invalid_date_count,
        "exact_duplicates_removed": exact_duplicates,
        "key_duplicates_detected": key_duplicates,
        "invalid_numeric_counts": invalid_numeric_counts,
        "negative_values_flagged": negative_flags,
        "missing_core_rows_dropped": missing_core,
        "missing_values_remaining": missing_by_col,
        "date_min": df["Date"].min(),
        "date_max": df["Date"].max(),
        "unique_dates": int(df["Date"].nunique()),
        "unique_stores": int(df["Store_ID"].nunique()),
        "unique_products": int(df["Product_ID"].nunique()),
        "unique_categories": int(df["Category"].nunique()),
    }

    return df, quality_report


@st.cache_data(show_spinner=False)
def load_default_dataset(path_str: str = str(DEFAULT_DATASET_PATH)) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and validate the default retail dataset from disk."""
    path = Path(path_str)
    if not path.exists():
        raise DatasetValidationError(
            f"Default dataset file not found at '{path}'. Please upload a valid retail CSV file in the sidebar."
        )
    raw_df = pd.read_csv(path)
    return validate_and_clean_dataset(raw_df)


@st.cache_data(show_spinner=False)
def load_uploaded_dataset(file_bytes: bytes, filename: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and validate a user-uploaded CSV or Excel dataset."""
    lower_name = filename.lower()
    buffer = io.BytesIO(file_bytes)
    if lower_name.endswith(".csv"):
        raw_df = pd.read_csv(buffer)
    elif lower_name.endswith((".xlsx", ".xls")):
        raw_df = pd.read_excel(buffer)
    else:
        raise DatasetValidationError(
            "Unsupported file format. Please upload a .csv or .xlsx/.xls file."
        )
    return validate_and_clean_dataset(raw_df)


def get_active_dataset() -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """
    Return the currently active cleaned DataFrame, quality report, and source label
    from Streamlit session state (loading the default CSV if none is loaded yet).
    """
    if "active_df" not in st.session_state or st.session_state["active_df"] is None:
        df, report = load_default_dataset()
        st.session_state["active_df"] = df
        st.session_state["quality_report"] = report
        st.session_state["dataset_source"] = "Default Dataset (retail_demand_stock_dataset.csv)"

    return (
        st.session_state["active_df"],
        st.session_state["quality_report"],
        st.session_state.get("dataset_source", "Default Dataset"),
    )
