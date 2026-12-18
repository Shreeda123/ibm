"""Page 3: Demand Prediction & Stock Planning (organized into 3 clean tabs)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import get_active_dataset
from utils.prediction import (
    compute_forecast_accuracy_pct,
    forecast_all_store_products,
    generate_product_store_forecast,
    get_or_train_model,
)
from utils.stock_planning import compute_stock_planning_table
from utils.ui_styles import (
    AMBER,
    EMERALD,
    ORANGE,
    RED,
    ROYAL_BLUE,
    SKY_BLUE,
    TEAL,
    apply_plotly_theme,
    render_accuracy_highlight,
    render_insight_card,
    render_kpi_card,
    render_page_header,
)


def _toggle_stock_order_row(store_id: str, product_id: str) -> None:
    """Toggle selected (Store_ID, Product_ID) row from the Stock Order table."""
    pair = (store_id, product_id)
    if st.session_state.get("sp_selected_pair") == pair:
        st.session_state["sp_selected_pair"] = None
    else:
        st.session_state["sp_selected_pair"] = pair


def _reset_stock_order_chart() -> None:
    """Clear Stock Order table selection and refresh comparison chart."""
    st.session_state["sp_selected_pair"] = None


def main() -> None:
    """Render Demand Prediction & Stock Planning across three clean tabs."""
    render_page_header(
        "Demand Prediction & Stock Planning",
        "Predict future product demand, check model accuracy, and plan stock replenishment.",
    )

    df, _, _ = get_active_dataset()
    products = sorted(df["Product_Name"].dropna().unique().tolist())
    stores = sorted(df["Store_ID"].dropna().unique().tolist())

    if not products or not stores:
        st.error("The dataset does not contain valid products and stores for forecasting.")
        return

    with st.spinner("Loading and evaluating Random Forest demand model..."):
        model_bundle = get_or_train_model(df)

    tab_forecast, tab_accuracy, tab_stock = st.tabs(
        ["Forecast", "Model Accuracy", "Stock Order"]
    )

    # ==================================================================
    # TAB 1: DEMAND FORECAST
    # ==================================================================
    with tab_forecast:
        st.warning(
            "**Educational Forecast Notice:** This dataset spans a limited historical period "
            f"({df['Date'].min().strftime('%d %b %Y')} to {df['Date'].max().strftime('%d %b %Y')}). "
            "Forecasts assume recent non-promotional pricing continues and are educational estimates, "
            "not guaranteed long-range retail projections."
        )

        st.markdown('<div class="section-title">Generate Demand Prediction</div>', unsafe_allow_html=True)

        if "pred_product" not in st.session_state or st.session_state["pred_product"] not in products:
            st.session_state["pred_product"] = products[0]
        if "pred_store" not in st.session_state or st.session_state["pred_store"] not in stores:
            st.session_state["pred_store"] = stores[0]
        if "pred_horizon" not in st.session_state:
            st.session_state["pred_horizon"] = 7

        def _reset_prediction_controls() -> None:
            st.session_state["pred_product"] = products[0]
            st.session_state["pred_store"] = stores[0]
            st.session_state["pred_horizon"] = 7
            st.session_state.pop("forecast_result", None)
            st.session_state.pop("forecast_stock_snapshot", None)

        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns([2.0, 1.3, 1.4, 1.2, 0.9])
            with c1:
                selected_product = st.selectbox(
                    "Product",
                    options=products,
                    key="pred_product",
                )
            with c2:
                selected_store = st.selectbox(
                    "Store",
                    options=stores,
                    key="pred_store",
                )
            with c3:
                selected_horizon = st.selectbox(
                    "Forecast Period",
                    options=[7, 14, 30],
                    format_func=lambda d: f"{d} days",
                    key="pred_horizon",
                )
            with c4:
                st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
                predict_clicked = st.button(
                    "Predict Demand",
                    type="primary",
                    key="predict_demand_btn",
                    width="stretch",
                )
            with c5:
                st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
                st.button(
                    "Reset",
                    key="reset_prediction_btn",
                    on_click=_reset_prediction_controls,
                    width="stretch",
                )

        if predict_clicked:
            with st.spinner("Generating Random Forest demand forecast and stock recommendation..."):
                try:
                    forecast_res = generate_product_store_forecast(
                        df=df,
                        pipeline=model_bundle["pipeline"],
                        product_name=selected_product,
                        store_id=selected_store,
                        horizon_days=int(selected_horizon),
                    )
                    single_pair_df = pd.DataFrame(
                        [
                            {
                                "Product_ID": forecast_res["product_id"],
                                "Product_Name": forecast_res["product_name"],
                                "Store_ID": forecast_res["store_id"],
                                "Predicted Demand": forecast_res["total_predicted_units"],
                            }
                        ]
                    )
                    single_stock = compute_stock_planning_table(df, single_pair_df, safety_stock_pct=0.20)
                    st.session_state["forecast_result"] = forecast_res
                    st.session_state["forecast_stock_snapshot"] = single_stock["table"].iloc[0].to_dict()
                except Exception as exc:
                    st.error(f"Could not generate demand prediction: {exc}")

        active_forecast = st.session_state.get("forecast_result")
        active_stock_row = st.session_state.get("forecast_stock_snapshot")

        if active_forecast is None or active_stock_row is None:
            st.info(
                "Select a **Product**, **Store**, and **Forecast Period** above, then click **Predict Demand** "
                "to generate demand and replenishment KPIs."
            )
        else:
            st.success(
                f"Showing **{active_forecast['horizon_days']}-day forecast** for **{active_forecast['product_name']}** "
                f"at Store **{active_forecast['store_id']}** (assumed Unit Price: "
                f"${active_forecast['base_price_assumed']:,.2f}, non-promotional baseline)."
            )

            p_k1, p_k2, p_k3, p_k4 = st.columns(4)
            with p_k1:
                render_kpi_card(
                    "Predicted Units Sold",
                    f"{active_forecast['total_predicted_units']:,.1f}",
                    f"Total over next {active_forecast['horizon_days']} days",
                    accent_color=ROYAL_BLUE,
                )
            with p_k2:
                render_kpi_card(
                    "Historical Average Demand",
                    f"{active_forecast['historical_avg_daily']:,.2f} / day",
                    "Observed store-product average",
                    accent_color=TEAL,
                )
            with p_k3:
                render_kpi_card(
                    "Recommended Stock",
                    f"{active_stock_row['Recommended Stock']:,.0f}",
                    "Predicted Demand + ceil(20% safety stock)",
                    accent_color=AMBER,
                )
            with p_k4:
                render_kpi_card(
                    "Suggested Replenishment",
                    f"{active_stock_row['Suggested Replenishment']:,.0f}",
                    f"Snapshot Stock_On_Hand: {active_stock_row['Stock_On_Hand']:,.0f} ({active_stock_row['Stock Status']})",
                    accent_color=ORANGE if active_stock_row["Suggested Replenishment"] > 0 else EMERALD,
                )

            hist_df = active_forecast["historical_df"]
            fut_df = active_forecast["forecast_df"]
            last_hist_date = hist_df["Date"].max()

            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(
                    x=hist_df["Date"],
                    y=hist_df["Actual_Units_Sold"],
                    mode="lines+markers",
                    name="Historical Actual Demand",
                    line=dict(color=ROYAL_BLUE, width=2.5),
                    marker=dict(size=5),
                    hovertemplate="Date: %{x|%d %b %Y}<br>Actual Units Sold: %{y:,.1f}<extra></extra>",
                )
            )
            connect_x = [last_hist_date] + fut_df["Date"].tolist()
            connect_y = [float(hist_df.iloc[-1]["Actual_Units_Sold"])] + fut_df["Predicted_Units_Sold"].tolist()
            fig_fc.add_trace(
                go.Scatter(
                    x=connect_x,
                    y=connect_y,
                    mode="lines+markers",
                    name="Predicted Future Demand",
                    line=dict(color=ORANGE, width=2.5, dash="dash"),
                    marker=dict(size=6, symbol="diamond"),
                    hovertemplate="Date: %{x|%d %b %Y}<br>Predicted Units: %{y:,.1f}<extra></extra>",
                )
            )

            divider_x = pd.Timestamp(last_hist_date).to_pydatetime()
            fig_fc.add_shape(
                type="line",
                x0=divider_x,
                x1=divider_x,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="#475569", width=1.8, dash="dot"),
            )
            fig_fc.add_annotation(
                x=divider_x,
                y=1.02,
                xref="x",
                yref="paper",
                text="Forecast Start",
                showarrow=False,
                font=dict(size=11, color="#334155"),
                xanchor="left",
            )
            fig_fc.update_layout(
                title=f"Product Demand Forecast — {active_forecast['product_name']} ({active_forecast['store_id']})",
                xaxis_title="Date",
                yaxis_title="Units Sold",
            )
            st.plotly_chart(apply_plotly_theme(fig_fc, height=410), width="stretch")

    # ==================================================================
    # TAB 2: MODEL ACCURACY
    # ==================================================================
    with tab_accuracy:
        split_info = model_bundle["split_info"]
        metrics = model_bundle["metrics"]
        baseline_metrics = model_bundle["baseline_metrics"]
        test_results_df = model_bundle["test_results_df"]

        forecast_acc_pct = float(
            metrics.get(
                "forecast_accuracy_pct",
                compute_forecast_accuracy_pct(
                    test_results_df["Actual_Units_Sold"],
                    test_results_df["Predicted_Units_Sold"],
                ),
            )
        )
        baseline_acc_pct = float(
            baseline_metrics.get(
                "forecast_accuracy_pct",
                compute_forecast_accuracy_pct(
                    test_results_df["Actual_Units_Sold"],
                    test_results_df["Baseline_Predicted"],
                ),
            )
        )
        mae_gain_pct = (
            ((baseline_metrics["mae"] - metrics["mae"]) / baseline_metrics["mae"]) * 100.0
            if baseline_metrics["mae"] > 0
            else 0.0
        )
        rmse_gain_pct = (
            ((baseline_metrics["rmse"] - metrics["rmse"]) / baseline_metrics["rmse"]) * 100.0
            if baseline_metrics["rmse"] > 0
            else 0.0
        )
        acc_gain_pts = forecast_acc_pct - baseline_acc_pct

        render_accuracy_highlight(
            forecast_accuracy_pct=forecast_acc_pct,
            r2_score_val=metrics["r2"],
            mae_gain_pct=mae_gain_pct,
            rmse_gain_pct=rmse_gain_pct,
            acc_gain_pts=acc_gain_pts,
        )

        st.caption(
            f"**Chronological Split (No Future Leakage):** Trained on **{split_info['train_rows']:,}** earlier records "
            f"({split_info['train_start'].strftime('%d %b %Y')} – {split_info['train_end'].strftime('%d %b %Y')}) "
            f"and evaluated on **{split_info['test_rows']:,}** held-out future records "
            f"({split_info['test_start'].strftime('%d %b %Y')} – {split_info['test_end'].strftime('%d %b %Y')}) "
            f"with `random_state={model_bundle['random_state']}`."
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card(
                "Forecast Accuracy (100% − WAPE)",
                f"{forecast_acc_pct:.2f}%",
                f"Baseline accuracy: {baseline_acc_pct:.2f}% ({acc_gain_pts:+.2f} pts)",
                accent_color=EMERALD if forecast_acc_pct >= 75.0 else AMBER,
            )
        with m2:
            render_kpi_card(
                "R² Score (Variance Explained)",
                f"{metrics['r2']:.4f}",
                f"Baseline R²: {baseline_metrics['r2']:.4f} ({metrics['r2'] - baseline_metrics['r2']:+.4f})",
                accent_color=EMERALD if metrics["r2"] >= 0.6 else AMBER,
            )
        with m3:
            render_kpi_card(
                "MAE — Mean Absolute Error",
                f"{metrics['mae']:.2f}",
                f"Baseline MAE: {baseline_metrics['mae']:.2f} ({mae_gain_pct:+.1f}% error drop)",
                accent_color=ROYAL_BLUE,
            )
        with m4:
            render_kpi_card(
                "RMSE — Root Mean Squared Error",
                f"{metrics['rmse']:.2f}",
                f"MSE: {metrics['mse']:.2f} · Baseline RMSE: {baseline_metrics['rmse']:.2f}",
                accent_color=TEAL,
            )

        with st.expander("What Do These Metrics Mean?", expanded=False):
            st.markdown(
                f"- **Forecast Accuracy ({forecast_acc_pct:.2f}%):** Computed as `100% − WAPE` (total absolute unit error divided by total actual units sold). Baseline mean-model accuracy is **{baseline_acc_pct:.2f}%**.\n"
                f"- **R² Score ({metrics['r2']:.4f}):** Share of demand variation explained (1.0 is perfect). Baseline mean-model R² is **{baseline_metrics['r2']:.4f}**.\n"
                f"- **MAE ({metrics['mae']:.2f}):** On average, predictions are off by about **{metrics['mae']:.2f} units** per store-product-day record (baseline: **{baseline_metrics['mae']:.2f}**).\n"
                f"- **MSE ({metrics['mse']:.2f}) & RMSE ({metrics['rmse']:.2f}):** Penalize larger prediction misses; RMSE expresses that typical error back in `Units_Sold` units (baseline RMSE: **{baseline_metrics['rmse']:.2f}**)."
            )

        eval_c1, eval_c2 = st.columns(2)
        with eval_c1:
            daily_test_df = (
                test_results_df.groupby("Date", as_index=False)[
                    ["Actual_Units_Sold", "Predicted_Units_Sold"]
                ]
                .mean()
                .sort_values("Date")
            )
            fig_test_line = go.Figure()
            fig_test_line.add_trace(
                go.Scatter(
                    x=daily_test_df["Date"],
                    y=daily_test_df["Actual_Units_Sold"],
                    mode="lines+markers",
                    name="Actual Units_Sold (Daily Avg)",
                    line=dict(color=ROYAL_BLUE, width=2.5),
                    hovertemplate="Date: %{x|%d %b %Y}<br>Actual Mean: %{y:.2f}<extra></extra>",
                )
            )
            fig_test_line.add_trace(
                go.Scatter(
                    x=daily_test_df["Date"],
                    y=daily_test_df["Predicted_Units_Sold"],
                    mode="lines+markers",
                    name="Predicted Units_Sold (Daily Avg)",
                    line=dict(color=ORANGE, width=2.5, dash="dash"),
                    hovertemplate="Date: %{x|%d %b %Y}<br>Predicted Mean: %{y:.2f}<extra></extra>",
                )
            )
            fig_test_line.update_layout(
                title="Actual vs Predicted Demand (Held-Out Test Dates)",
                xaxis_title="Held-Out Test Date",
                yaxis_title="Mean Units Sold per Record",
            )
            st.plotly_chart(apply_plotly_theme(fig_test_line, height=390), width="stretch")

        with eval_c2:
            scatter_df = (
                test_results_df.sample(n=1500, random_state=42)
                if len(test_results_df) > 1500
                else test_results_df
            )
            min_val = float(
                min(
                    scatter_df["Actual_Units_Sold"].min(),
                    scatter_df["Predicted_Units_Sold"].min(),
                )
            )
            max_val = float(
                max(
                    scatter_df["Actual_Units_Sold"].max(),
                    scatter_df["Predicted_Units_Sold"].max(),
                )
            )
            fig_scatter = go.Figure()
            fig_scatter.add_trace(
                go.Scatter(
                    x=scatter_df["Actual_Units_Sold"],
                    y=scatter_df["Predicted_Units_Sold"],
                    mode="markers",
                    name="Test Predictions",
                    marker=dict(color=TEAL, opacity=0.5, size=6),
                    hovertemplate="Actual: %{x:,.0f}<br>Predicted: %{y:.2f}<extra></extra>",
                )
            )
            fig_scatter.add_trace(
                go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode="lines",
                    name="Perfect Prediction (y = x)",
                    line=dict(color="#DC2626", width=2, dash="dash"),
                )
            )
            fig_scatter.update_layout(
                title="Actual vs Predicted Units Sold (Test Set Scatter)",
                xaxis_title="Actual Units_Sold",
                yaxis_title="Predicted Units_Sold",
            )
            st.plotly_chart(apply_plotly_theme(fig_scatter, height=390), width="stretch")

    # ==================================================================
    # TAB 3: STOCK ORDER & REPLENISHMENT
    # ==================================================================
    with tab_stock:
        planning_horizon = int(st.session_state.get("pred_horizon", 7))
        with st.spinner(f"Computing {planning_horizon}-day stock replenishment plan..."):
            all_forecasts_df = forecast_all_store_products(
                df=df,
                pipeline=model_bundle["pipeline"],
                horizon_days=planning_horizon,
            )
            stock_plan = compute_stock_planning_table(
                df=df,
                forecast_totals_df=all_forecasts_df,
                safety_stock_pct=0.20,
            )

        plan_kpis = stock_plan["kpis"]
        snapshot_str = (
            stock_plan["snapshot_date"].strftime("%d %b %Y")
            if stock_plan["snapshot_date"] is not None
            else "N/A"
        )

        sk1, sk2, sk3, sk4 = st.columns(4)
        with sk1:
            render_kpi_card(
                "Total Stock On Hand",
                f"{plan_kpis['total_stock_on_hand']:,.0f}",
                f"Latest snapshot as of {snapshot_str}",
                accent_color=ROYAL_BLUE,
            )
        with sk2:
            render_kpi_card(
                "Products with Low Stock",
                f"{plan_kpis['low_stock_count']:,}",
                "Below Recommended Stock buffer",
                accent_color=AMBER,
            )
        with sk3:
            render_kpi_card(
                "Products Requiring Replenishment",
                f"{plan_kpis['replenishment_required_count']:,}",
                "Pairs with Suggested Replenishment > 0",
                accent_color=RED,
            )
        with sk4:
            render_kpi_card(
                "Total Suggested Replenishment",
                f"{plan_kpis['total_suggested_replenishment']:,.0f}",
                f"Units needed ({planning_horizon}-day horizon)",
                accent_color=ORANGE,
            )

        st.info(
            f"**Replenishment Rule ({planning_horizon}-Day Horizon):** "
            "`Recommended Stock = Predicted Demand + ceil(20% Safety Stock)` and "
            "`Suggested Replenishment = max(0, Recommended Stock - Stock_On_Hand)`. "
            f"Uses each store-product's latest snapshot `Stock_On_Hand` (as of **{snapshot_str}**), not live warehouse inventory."
        )

        plan_table = stock_plan["table"]
        f_col1, f_spacer, f_reset = st.columns([1.4, 2.6, 1.0])
        with f_col1:
            plan_store_filter = st.selectbox(
                "Filter Table by Store",
                options=["All Stores"] + stores,
                key="stock_plan_store_filter",
            )
        display_plan_df = (
            plan_table
            if plan_store_filter == "All Stores"
            else plan_table[plan_table["Store_ID"] == plan_store_filter].copy()
        )

        selected_pair = st.session_state.get("sp_selected_pair")
        selected_plan_row = None
        if selected_pair is not None and not display_plan_df.empty:
            matched = display_plan_df[
                (display_plan_df["Store_ID"] == selected_pair[0])
                & (display_plan_df["Product_ID"] == selected_pair[1])
            ]
            if not matched.empty:
                selected_plan_row = matched.iloc[0]
            else:
                st.session_state["sp_selected_pair"] = None
                selected_pair = None

        with f_reset:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Reset Chart",
                key="sp_reset_chart_btn",
                on_click=_reset_stock_order_chart,
                width="stretch",
                disabled=(selected_plan_row is None),
            )

        st.caption(
            "Click any row button below to inspect its Stock vs Forecast breakdown and highlight it on the comparison chart."
        )
        with st.container(border=True, height=400, key="row_tbl_sp_stock"):
            st.markdown(
                "**Product_ID · Product_Name (Store_ID) — Stock | Predicted | Recommended | Order Qty | Status**"
            )
            for _, row in display_plan_df.iterrows():
                pid = str(row["Product_ID"])
                pname = str(row["Product_Name"])
                sid = str(row["Store_ID"])
                soh = int(row["Stock_On_Hand"])
                pred_d = int(row["Predicted Demand"])
                rec_s = int(row["Recommended Stock"])
                sug_r = int(row["Suggested Replenishment"])
                status = str(row["Stock Status"])
                badge = (
                    "🔴 Replenishment Required"
                    if status == "Replenishment Required"
                    else ("🟡 Low Stock" if status == "Low Stock" else "🟢 Sufficient Stock")
                )
                is_sel = selected_pair == (sid, pid)
                label = (
                    f"{pid} · {pname} ({sid})  —  "
                    f"Stock: {soh:,} | Pred: {pred_d:,} | Rec: {rec_s:,} | Order: +{sug_r:,} | {badge}"
                )
                st.button(
                    label,
                    key=f"sp_row_btn_{sid}_{pid}",
                    type="primary" if is_sel else "secondary",
                    width="stretch",
                    on_click=_toggle_stock_order_row,
                    args=(sid, pid),
                )

        if selected_plan_row is not None:
            sel_prod_name = str(selected_plan_row["Product_Name"])
            sel_store_id = str(selected_plan_row["Store_ID"])
            st.markdown(
                f'<div class="section-title">Selected Item Breakdown — {sel_prod_name} ({sel_store_id})</div>',
                unsafe_allow_html=True,
            )
            item_metrics = ["Stock_On_Hand", "Predicted Demand", "Recommended Stock", "Suggested Replenishment"]
            item_vals = [float(selected_plan_row[m]) for m in item_metrics]
            item_colors = [TEAL, ROYAL_BLUE, AMBER, ORANGE]
            fig_item = go.Figure(
                go.Bar(
                    x=item_vals,
                    y=item_metrics,
                    orientation="h",
                    marker_color=item_colors,
                    text=[f"{v:,.0f}" for v in item_vals],
                    textposition="outside",
                    hovertemplate="%{y}: %{x:,.0f} units<extra></extra>",
                )
            )
            fig_item.update_layout(
                title=f"Inventory vs Forecast Demand — {sel_prod_name} (Store {sel_store_id} | {selected_plan_row['Stock Status']})",
                xaxis_title="Units",
                yaxis_title="",
            )
            st.plotly_chart(apply_plotly_theme(fig_item, height=280), width="stretch")

        st.markdown(
            '<div class="section-title">Stock vs Predicted Demand (Top 10 Products)</div>',
            unsafe_allow_html=True,
        )
        top10_comp = stock_plan["top10_comparison"].sort_values("Predicted Demand", ascending=True).copy()
        selected_comp_prod = str(selected_plan_row["Product_Name"]) if selected_plan_row is not None else None
        if selected_comp_prod is not None and selected_comp_prod not in set(top10_comp["Product_Name"]):
            # Aggregate selected product across all stores so it appears cleanly in the comparison chart
            sel_agg = plan_table[plan_table["Product_Name"] == selected_comp_prod]
            if not sel_agg.empty:
                extra_row = pd.DataFrame(
                    [
                        {
                            "Product_ID": sel_agg["Product_ID"].iloc[0],
                            "Product_Name": selected_comp_prod,
                            "Stock_On_Hand": int(sel_agg["Stock_On_Hand"].sum()),
                            "Predicted Demand": int(sel_agg["Predicted Demand"].sum()),
                            "Recommended_Stock": int(sel_agg["Recommended Stock"].sum()),
                            "Suggested_Replenishment": int(sel_agg["Suggested Replenishment"].sum()),
                        }
                    ]
                )
                top10_comp = pd.concat([extra_row, top10_comp], ignore_index=True)

        soh_colors = (
            [TEAL if str(p) == selected_comp_prod else "#99F6E4" for p in top10_comp["Product_Name"]]
            if selected_comp_prod is not None
            else TEAL
        )
        pred_colors = (
            [ORANGE if str(p) == selected_comp_prod else "#93C5FD" for p in top10_comp["Product_Name"]]
            if selected_comp_prod is not None
            else ROYAL_BLUE
        )

        fig_comp = go.Figure()
        fig_comp.add_trace(
            go.Bar(
                y=top10_comp["Product_Name"],
                x=top10_comp["Stock_On_Hand"],
                name="Stock_On_Hand",
                orientation="h",
                marker_color=soh_colors,
                hovertemplate="Product: %{y}<br>Stock On Hand: %{x:,.0f}<extra></extra>",
            )
        )
        fig_comp.add_trace(
            go.Bar(
                y=top10_comp["Product_Name"],
                x=top10_comp["Predicted Demand"],
                name=f"Predicted Demand ({planning_horizon}d)",
                orientation="h",
                marker_color=pred_colors,
                hovertemplate="Product: %{y}<br>Predicted Demand: %{x:,.0f}<extra></extra>",
            )
        )
        comp_title = (
            f"Stock_On_Hand vs Predicted {planning_horizon}-Day Demand (Highlighted: {selected_comp_prod})"
            if selected_comp_prod is not None
            else f"Stock_On_Hand vs Predicted {planning_horizon}-Day Demand (Top 10 Products)"
        )
        fig_comp.update_layout(
            barmode="group",
            title=comp_title,
            xaxis_title="Units",
            yaxis_title="Product_Name",
        )
        st.plotly_chart(apply_plotly_theme(fig_comp, height=430), width="stretch")

        st.markdown('<div class="section-title">Actionable Recommendations</div>', unsafe_allow_html=True)
        recs = stock_plan["recommendations"]
        insuff_list = recs.get("insufficient", [])
        suff_list = recs.get("sufficient", [])
        high_list = recs.get("highest_demand", [])

        insuff_text = (
            "; ".join(
                f"{r['Product_Name']} ({r['Store_ID']}: +{int(r['Suggested Replenishment']):,} units)"
                for r in insuff_list[:3]
            )
            if insuff_list
            else "No store-product pairs have Stock_On_Hand below predicted demand."
        )
        suff_text = (
            "; ".join(
                f"{r['Product_Name']} ({r['Store_ID']}: {int(r['Stock_On_Hand']):,} on hand vs {int(r['Recommended Stock']):,} rec.)"
                for r in suff_list[:3]
            )
            if suff_list
            else "No store-product pairs currently exceed Recommended Stock for this horizon."
        )
        high_text = (
            "; ".join(
                f"{r['Product_Name']} ({int(r['Predicted_Demand']):,} units)"
                for r in high_list[:3]
            )
            if high_list
            else "No demand forecasts available."
        )

        rec_c1, rec_c2, rec_c3 = st.columns(3)
        with rec_c1:
            render_insight_card(
                "Likely Insufficient Stock",
                f"{plan_kpis['replenishment_required_count']:,} Pair(s) Need Restock",
                insuff_text,
                accent_color=RED,
            )
        with rec_c2:
            render_insight_card(
                "Sufficient Stock Coverage",
                f"{len(suff_list):,}+ Top Covered Pair(s)" if suff_list else "Monitor Closely",
                suff_text,
                accent_color=EMERALD,
            )
        with rec_c3:
            render_insight_card(
                "Highest Predicted Demand",
                high_list[0]["Product_Name"] if high_list else "N/A",
                high_text,
                accent_color=ROYAL_BLUE,
            )


main()
