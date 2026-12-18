"""Stock planning, safety-stock calculation, and replenishment recommendations."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def compute_stock_planning_table(
    df: pd.DataFrame,
    forecast_totals_df: pd.DataFrame,
    safety_stock_pct: float = 0.20,
) -> Dict[str, Any]:
    """
    Combine latest valid Stock_On_Hand snapshots per (Store_ID, Product_ID) with
    model-predicted demand over the forecast period to recommend stock replenishment.

    Formulas:
      Safety Stock = ceil(safety_stock_pct * Predicted Demand)
      Recommended Stock = Predicted Demand + Safety Stock
      Suggested Replenishment = max(0, Recommended Stock - Stock_On_Hand)

    Status labels:
      - Replenishment Required: Stock_On_Hand < Predicted Demand
      - Low Stock: Predicted Demand <= Stock_On_Hand < Recommended Stock
      - Sufficient Stock: Stock_On_Hand >= Recommended Stock
    """
    if df.empty or forecast_totals_df.empty:
        empty_df = pd.DataFrame(
            columns=[
                "Product_ID",
                "Product_Name",
                "Store_ID",
                "Stock_On_Hand",
                "Predicted Demand",
                "Recommended Stock",
                "Suggested Replenishment",
                "Stock Status",
            ]
        )
        return {
            "table": empty_df,
            "kpis": {
                "total_stock_on_hand": 0,
                "low_stock_count": 0,
                "replenishment_required_count": 0,
                "total_suggested_replenishment": 0,
            },
            "top10_comparison": pd.DataFrame(),
            "recommendations": {
                "insufficient": [],
                "sufficient": [],
                "highest_demand": [],
            },
            "snapshot_date": None,
        }

    # Latest non-null Stock_On_Hand snapshot per (Store_ID, Product_ID) — never sum across dates
    valid_stock = df.dropna(subset=["Stock_On_Hand"]).sort_values("Date")
    latest_stock = (
        valid_stock.groupby(["Store_ID", "Product_ID"], as_index=False)
        .last()[["Store_ID", "Product_ID", "Date", "Stock_On_Hand"]]
        .rename(columns={"Date": "Snapshot_Date"})
    )

    merged = forecast_totals_df.merge(
        latest_stock, on=["Store_ID", "Product_ID"], how="left"
    )
    snapshot_date = (
        pd.Timestamp(merged["Snapshot_Date"].max())
        if merged["Snapshot_Date"].notna().any()
        else None
    )

    merged["Stock_On_Hand"] = merged["Stock_On_Hand"].fillna(0).round(0).astype(int)
    merged["Predicted Demand"] = merged["Predicted Demand"].round(0).astype(int)

    safety_units = np.ceil(merged["Predicted Demand"] * float(safety_stock_pct)).astype(int)
    merged["Recommended Stock"] = (merged["Predicted Demand"] + safety_units).astype(int)
    merged["Suggested Replenishment"] = np.maximum(
        0, merged["Recommended Stock"] - merged["Stock_On_Hand"]
    ).astype(int)

    def _classify_status(row: pd.Series) -> str:
        if row["Stock_On_Hand"] < row["Predicted Demand"]:
            return "Replenishment Required"
        if row["Stock_On_Hand"] < row["Recommended Stock"]:
            return "Low Stock"
        return "Sufficient Stock"

    merged["Stock Status"] = merged.apply(_classify_status, axis=1)

    table_cols = [
        "Product_ID",
        "Product_Name",
        "Store_ID",
        "Stock_On_Hand",
        "Predicted Demand",
        "Recommended Stock",
        "Suggested Replenishment",
        "Stock Status",
    ]
    plan_table = (
        merged[table_cols]
        .sort_values(["Suggested Replenishment", "Predicted Demand"], ascending=[False, False])
        .reset_index(drop=True)
    )

    total_stock = int(plan_table["Stock_On_Hand"].sum())
    low_stock_count = int((plan_table["Stock Status"] == "Low Stock").sum())
    replenish_req_count = int((plan_table["Suggested Replenishment"] > 0).sum())
    total_replenish_units = int(plan_table["Suggested Replenishment"].sum())

    # Top 10 products aggregated across stores for the Stock Comparison Chart
    product_agg = (
        plan_table.groupby(["Product_ID", "Product_Name"], as_index=False)
        .agg(
            Stock_On_Hand=("Stock_On_Hand", "sum"),
            Predicted_Demand=("Predicted Demand", "sum"),
            Recommended_Stock=("Recommended Stock", "sum"),
            Suggested_Replenishment=("Suggested Replenishment", "sum"),
        )
        .sort_values("Predicted_Demand", ascending=False)
        .reset_index(drop=True)
    )

    top10_comp = (
        product_agg.head(10)
        .rename(columns={"Predicted_Demand": "Predicted Demand"})
        .reset_index(drop=True)
    )

    # Dynamic recommendations derived directly from computed results
    insufficient_rows = plan_table[
        plan_table["Stock Status"] == "Replenishment Required"
    ].head(5)
    sufficient_rows = (
        plan_table[plan_table["Stock Status"] == "Sufficient Stock"]
        .sort_values("Stock_On_Hand", ascending=False)
        .head(5)
    )
    highest_demand_prods = product_agg.head(5)

    return {
        "table": plan_table,
        "kpis": {
            "total_stock_on_hand": total_stock,
            "low_stock_count": low_stock_count,
            "replenishment_required_count": replenish_req_count,
            "total_suggested_replenishment": total_replenish_units,
        },
        "top10_comparison": top10_comp,
        "recommendations": {
            "insufficient": insufficient_rows.to_dict(orient="records"),
            "sufficient": sufficient_rows.to_dict(orient="records"),
            "highest_demand": highest_demand_prods.to_dict(orient="records"),
        },
        "snapshot_date": snapshot_date,
    }
