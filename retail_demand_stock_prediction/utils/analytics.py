"""Reusable analytics, KPI, trend, descriptive statistics, and stock overview calculations."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

CORRELATION_COLUMNS = [
    "Units_Sold",
    "Unit_Price",
    "Discount_Percent",
    "Revenue",
    "Stock_Received",
    "Stock_On_Hand",
]


def compute_overview_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute the six KPI metrics for Page 1: Overview Dashboard."""
    if df.empty:
        return {
            "total_revenue": 0.0,
            "total_units_sold": 0,
            "avg_revenue": 0.0,
            "avg_units_per_record": 0.0,
            "total_products": 0,
            "total_stores": 0,
        }

    return {
        "total_revenue": float(df["Revenue"].sum()),
        "total_units_sold": int(df["Units_Sold"].sum()),
        "avg_revenue": float(df["Revenue"].mean()),
        "avg_units_per_record": float(df["Units_Sold"].mean()),
        "total_products": int(df["Product_ID"].nunique()),
        "total_stores": int(df["Store_ID"].nunique()),
    }


def compute_daily_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily total Revenue and Units_Sold across the filtered records."""
    if df.empty:
        return pd.DataFrame(columns=["Date", "Revenue", "Units_Sold"])

    daily = (
        df.groupby("Date", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units_Sold=("Units_Sold", "sum"))
        .sort_values("Date")
    )
    return daily


def compute_category_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate total Revenue by Category sorted from highest to lowest."""
    if df.empty:
        return pd.DataFrame(columns=["Category", "Revenue", "Units_Sold"])

    cat = (
        df.groupby("Category", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units_Sold=("Units_Sold", "sum"))
        .sort_values("Revenue", ascending=False)
        .reset_index(drop=True)
    )
    return cat


def compute_top_products(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return the top N selling products ordered descending by total Units_Sold."""
    if df.empty:
        return pd.DataFrame(columns=["Product_Name", "Units_Sold", "Revenue"])

    prod = (
        df.groupby("Product_Name", as_index=False)
        .agg(Units_Sold=("Units_Sold", "sum"), Revenue=("Revenue", "sum"))
        .sort_values("Units_Sold", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return prod


def compute_stock_overview(
    df: pd.DataFrame,
    recent_days: int = 14,
    cover_days_threshold: float = 2.5,
) -> Dict[str, Any]:
    """
    Compute product-level Stock Overview using the latest valid Stock_On_Hand snapshot
    per (Store_ID, Product_ID) rather than summing stock across dates.
    """
    if df.empty:
        empty_tbl = pd.DataFrame(
            columns=[
                "Product_ID",
                "Product_Name",
                "Category",
                "Stock_On_Hand",
                "Recent Average Demand",
                "Days of Cover",
                "Suggested Action",
            ]
        )
        return {
            "table": empty_tbl,
            "total_stock_on_hand": 0,
            "low_stock_count": 0,
            "snapshot_date": None,
        }

    valid_stock = df.dropna(subset=["Stock_On_Hand"]).copy()
    if valid_stock.empty:
        empty_tbl = pd.DataFrame(
            columns=[
                "Product_ID",
                "Product_Name",
                "Category",
                "Stock_On_Hand",
                "Recent Average Demand",
                "Days of Cover",
                "Suggested Action",
            ]
        )
        return {
            "table": empty_tbl,
            "total_stock_on_hand": 0,
            "low_stock_count": 0,
            "snapshot_date": None,
        }

    # Latest valid stock snapshot per Store_ID + Product_ID (never sum across dates!)
    latest_per_store_prod = (
        valid_stock.sort_values("Date")
        .groupby(["Store_ID", "Product_ID", "Product_Name", "Category"], as_index=False)
        .last()
    )
    snapshot_date = latest_per_store_prod["Date"].max()

    # Recent average daily demand per Store_ID + Product_ID over the trailing recent_days window
    max_date = df["Date"].max()
    cutoff_date = max_date - pd.Timedelta(days=max(recent_days - 1, 0))
    recent_df = df[df["Date"] >= cutoff_date]
    recent_demand = (
        recent_df.groupby(["Store_ID", "Product_ID"], as_index=False)["Units_Sold"]
        .mean()
        .rename(columns={"Units_Sold": "Recent_Avg_Store_Demand"})
    )

    merged = latest_per_store_prod.merge(
        recent_demand, on=["Store_ID", "Product_ID"], how="left"
    )
    merged["Recent_Avg_Store_Demand"] = merged["Recent_Avg_Store_Demand"].fillna(0.0)

    # Aggregate across selected stores for each product so Stock_On_Hand and
    # Recent Average Demand cover the exact same set of selected stores
    product_stock = (
        merged.groupby(["Product_ID", "Product_Name", "Category"], as_index=False)
        .agg(
            Stock_On_Hand=("Stock_On_Hand", "sum"),
            Recent_Avg_Demand=("Recent_Avg_Store_Demand", "sum"),
        )
    )

    product_stock["Days of Cover"] = np.where(
        product_stock["Recent_Avg_Demand"] > 0,
        product_stock["Stock_On_Hand"] / product_stock["Recent_Avg_Demand"],
        np.inf,
    )

    def _suggest_action(row: pd.Series) -> str:
        if row["Recent_Avg_Demand"] <= 0:
            return "Adequate Cover"
        if row["Stock_On_Hand"] < cover_days_threshold * row["Recent_Avg_Demand"]:
            return "Low Stock — Plan Reorder"
        return "Adequate Cover"

    product_stock["Suggested Action"] = product_stock.apply(_suggest_action, axis=1)
    product_stock = product_stock.rename(
        columns={"Recent_Avg_Demand": "Recent Average Demand"}
    )

    product_stock["Stock_On_Hand"] = product_stock["Stock_On_Hand"].round(0).astype(int)
    product_stock["Recent Average Demand"] = product_stock["Recent Average Demand"].round(2)
    product_stock["Days of Cover"] = product_stock["Days of Cover"].round(2)

    product_stock = product_stock.sort_values(
        ["Days of Cover", "Stock_On_Hand"], ascending=[True, True]
    ).reset_index(drop=True)

    total_stock = int(product_stock["Stock_On_Hand"].sum())
    low_stock_count = int(
        (product_stock["Suggested Action"] == "Low Stock — Plan Reorder").sum()
    )

    return {
        "table": product_stock,
        "total_stock_on_hand": total_stock,
        "low_stock_count": low_stock_count,
        "snapshot_date": snapshot_date,
    }


def compute_business_insights(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate the three dynamically calculated business insights for Page 1."""
    if df.empty:
        return {
            "best_product": None,
            "best_product_units": 0,
            "best_product_share": 0.0,
            "top_category": None,
            "top_category_revenue": 0.0,
            "top_category_share": 0.0,
            "top_store": None,
            "top_store_revenue": 0.0,
            "top_store_share": 0.0,
        }

    total_units = float(df["Units_Sold"].sum())
    total_rev = float(df["Revenue"].sum())

    prod_units = df.groupby("Product_Name")["Units_Sold"].sum().sort_values(ascending=False)
    best_prod = str(prod_units.index[0])
    best_prod_units = int(prod_units.iloc[0])
    best_prod_share = (best_prod_units / total_units * 100.0) if total_units > 0 else 0.0

    cat_rev = df.groupby("Category")["Revenue"].sum().sort_values(ascending=False)
    top_cat = str(cat_rev.index[0])
    top_cat_rev = float(cat_rev.iloc[0])
    top_cat_share = (top_cat_rev / total_rev * 100.0) if total_rev > 0 else 0.0

    store_rev = df.groupby("Store_ID")["Revenue"].sum().sort_values(ascending=False)
    top_store = str(store_rev.index[0])
    top_store_rev = float(store_rev.iloc[0])
    top_store_share = (top_store_rev / total_rev * 100.0) if total_rev > 0 else 0.0

    return {
        "best_product": best_prod,
        "best_product_units": best_prod_units,
        "best_product_share": best_prod_share,
        "top_category": top_cat,
        "top_category_revenue": top_cat_rev,
        "top_category_share": top_cat_share,
        "top_store": top_store,
        "top_store_revenue": top_store_rev,
        "top_store_share": top_store_share,
    }


def compute_sales_analysis_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute the four KPI metrics for Page 2: Sales & Statistical Analysis."""
    if df.empty:
        return {
            "total_revenue": 0.0,
            "total_units_sold": 0,
            "avg_unit_price": 0.0,
            "avg_discount_pct": 0.0,
        }

    return {
        "total_revenue": float(df["Revenue"].sum()),
        "total_units_sold": int(df["Units_Sold"].sum()),
        "avg_unit_price": float(df["Unit_Price"].mean()),
        "avg_discount_pct": float(df["Discount_Percent"].mean()),
    }


def compute_monthly_revenue_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate total Revenue by calendar month."""
    if df.empty:
        return pd.DataFrame(columns=["Month_Label", "Month_Sort", "Revenue", "Units_Sold"])

    temp = df.copy()
    temp["Month_Sort"] = temp["Date"].dt.to_period("M").dt.to_timestamp()
    temp["Month_Label"] = temp["Date"].dt.strftime("%b %Y")

    monthly = (
        temp.groupby(["Month_Sort", "Month_Label"], as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units_Sold=("Units_Sold", "sum"))
        .sort_values("Month_Sort")
        .reset_index(drop=True)
    )
    return monthly


def compute_promotion_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Compare average Units_Sold and average Revenue for Promotion = Yes vs No."""
    if df.empty:
        return pd.DataFrame(
            columns=["Promotion_Label", "Avg_Units_Sold", "Avg_Revenue", "Record_Count"]
        )

    comp = (
        df.groupby("Promotion_Label", as_index=False)
        .agg(
            Avg_Units_Sold=("Units_Sold", "mean"),
            Avg_Revenue=("Revenue", "mean"),
            Record_Count=("Units_Sold", "count"),
        )
        .sort_values("Promotion_Label", ascending=False)
        .reset_index(drop=True)
    )
    return comp


def compute_store_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate total Revenue and Units_Sold per Store_ID."""
    if df.empty:
        return pd.DataFrame(columns=["Store_ID", "Revenue", "Units_Sold"])

    stores = (
        df.groupby("Store_ID", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units_Sold=("Units_Sold", "sum"))
        .sort_values("Revenue", ascending=False)
        .reset_index(drop=True)
    )
    return stores


def compute_descriptive_statistics(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Calculate Count, Sum, Mean, Median, Mode, Minimum, Maximum, Variance,
    and Standard Deviation dynamically using Pandas.
    """
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    if series.empty:
        return pd.DataFrame(columns=["Statistic", "Value"])

    mode_vals = series.mode()
    mode_value = float(mode_vals.iloc[0]) if not mode_vals.empty else float("nan")

    stats_rows: List[Dict[str, Any]] = [
        {"Statistic": "Count", "Value": float(series.count())},
        {"Statistic": "Sum", "Value": float(series.sum())},
        {"Statistic": "Mean", "Value": float(series.mean())},
        {"Statistic": "Median", "Value": float(series.median())},
        {"Statistic": "Mode", "Value": mode_value},
        {"Statistic": "Minimum", "Value": float(series.min())},
        {"Statistic": "Maximum", "Value": float(series.max())},
        {"Statistic": "Variance", "Value": float(series.var(ddof=1))},
        {"Statistic": "Standard Deviation", "Value": float(series.std(ddof=1))},
    ]
    return pd.DataFrame(stats_rows)


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix across the six specified numeric columns."""
    available_cols = [c for c in CORRELATION_COLUMNS if c in df.columns]
    if df.empty or len(available_cols) < 2:
        return pd.DataFrame()

    num_df = df[available_cols].apply(pd.to_numeric, errors="coerce")
    return num_df.corr(method="pearson")
