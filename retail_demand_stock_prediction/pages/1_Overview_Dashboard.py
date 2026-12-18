"""Page 1: Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.analytics import (
    compute_business_insights,
    compute_category_revenue,
    compute_daily_trends,
    compute_overview_kpis,
    compute_stock_overview,
    compute_top_products,
)
from utils.data_loader import get_active_dataset
from utils.preprocessing import apply_filters, get_filter_options
from utils.ui_styles import (
    AMBER,
    CATEGORY_COLORS,
    EMERALD,
    ORANGE,
    ROYAL_BLUE,
    SKY_BLUE,
    TEAL,
    apply_plotly_theme,
    render_insight_card,
    render_kpi_card,
    render_page_header,
)


def _select_overview_product(product_name: str, category: str) -> None:
    """Toggle selected product row from the Stock Overview interactive table."""
    if st.session_state.get("ov_selected_product") == product_name:
        st.session_state["ov_selected_product"] = None
        st.session_state["ov_selected_category"] = None
    else:
        st.session_state["ov_selected_product"] = product_name
        st.session_state["ov_selected_category"] = category


def _reset_overview_chart_selection() -> None:
    """Clear selected Stock Overview row and refresh overview charts."""
    st.session_state["ov_selected_product"] = None
    st.session_state["ov_selected_category"] = None


def main() -> None:
    """Render the Overview Dashboard page."""
    render_page_header(
        "Overview Dashboard",
        "Monitor retail sales, product demand, and stock performance.",
    )

    df, _, _ = get_active_dataset()
    options = get_filter_options(df)

    default_date_range = (options["min_date"], options["max_date"])
    default_stores = list(options["stores"])
    default_categories = list(options["categories"])

    def _reset_overview_filters() -> None:
        st.session_state["ov_date_range"] = default_date_range
        st.session_state["ov_stores"] = default_stores
        st.session_state["ov_categories"] = default_categories

    # Initialize filter state safely
    if "ov_date_range" not in st.session_state:
        st.session_state["ov_date_range"] = default_date_range
    if "ov_stores" not in st.session_state:
        st.session_state["ov_stores"] = default_stores
    if "ov_categories" not in st.session_state:
        st.session_state["ov_categories"] = default_categories

    # Filter Bar
    with st.container(border=True):
        f_col1, f_col2, f_col3, f_col4 = st.columns([2.2, 2.0, 2.2, 1.0])
        with f_col1:
            selected_dates = st.date_input(
                "Date Range",
                min_value=options["min_date"],
                max_value=options["max_date"],
                key="ov_date_range",
            )
        with f_col2:
            selected_stores = st.multiselect(
                "Store",
                options=options["stores"],
                key="ov_stores",
            )
        with f_col3:
            selected_categories = st.multiselect(
                "Product Category",
                options=options["categories"],
                key="ov_categories",
            )
        with f_col4:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Reset Filters",
                key="ov_reset_btn",
                on_click=_reset_overview_filters,
                width="stretch",
            )

    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
        date_range = (selected_dates[0], selected_dates[1])
    elif isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 1:
        date_range = (selected_dates[0], selected_dates[0])
    else:
        date_range = (selected_dates, selected_dates)

    filtered_df = apply_filters(
        df,
        date_range=date_range,
        stores=selected_stores,
        categories=selected_categories,
    )

    if filtered_df.empty:
        st.warning("No records match the selected filters. Adjust or reset the filters to view dashboard metrics.")
        return

    # B. Six KPI Cards
    kpis = compute_overview_kpis(filtered_df)
    kpi_cols = st.columns(6)
    with kpi_cols[0]:
        render_kpi_card(
            "Total Revenue",
            f"${kpis['total_revenue']:,.2f}",
            "Sum of filtered Revenue",
            accent_color=ROYAL_BLUE,
        )
    with kpi_cols[1]:
        render_kpi_card(
            "Total Units Sold",
            f"{kpis['total_units_sold']:,.0f}",
            "Sum of filtered Units_Sold",
            accent_color=SKY_BLUE,
        )
    with kpi_cols[2]:
        render_kpi_card(
            "Average Revenue",
            f"${kpis['avg_revenue']:,.2f}",
            "Mean Revenue per record",
            accent_color=TEAL,
        )
    with kpi_cols[3]:
        render_kpi_card(
            "Average Daily Demand",
            f"{kpis['avg_units_per_record']:,.2f}",
            "Avg units sold per record (store-product-day)",
            accent_color=ORANGE,
        )
    with kpi_cols[4]:
        render_kpi_card(
            "Total Products",
            f"{kpis['total_products']:,}",
            "Unique Product_ID count",
            accent_color=EMERALD,
        )
    with kpi_cols[5]:
        render_kpi_card(
            "Total Stores",
            f"{kpis['total_stores']:,}",
            "Unique Store_ID count",
            accent_color=AMBER,
        )

    # C. Charts (precompute Stock Overview so clickable row buttons drive the charts above)
    stock_info = compute_stock_overview(filtered_df, recent_days=14, cover_days_threshold=2.5)
    stock_table = stock_info["table"]

    selected_product = st.session_state.get("ov_selected_product")
    selected_category = st.session_state.get("ov_selected_category")
    if selected_product and not stock_table.empty:
        valid_prods = set(stock_table["Product_Name"].astype(str))
        if selected_product not in valid_prods:
            selected_product = None
            selected_category = None
            st.session_state["ov_selected_product"] = None
            st.session_state["ov_selected_category"] = None

    title_col, reset_col = st.columns([5.0, 1.0])
    with title_col:
        st.markdown('<div class="section-title">Sales & Demand Trends</div>', unsafe_allow_html=True)
    with reset_col:
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        st.button(
            "Reset Chart",
            key="ov_reset_chart_btn",
            on_click=_reset_overview_chart_selection,
            width="stretch",
            disabled=(selected_product is None),
        )

    if selected_product is not None:
        st.info(
            f"**Selected Product:** Showing daily trends and highlights for **{selected_product}** "
            f"({selected_category}). Click the same row again or click **Reset Chart** to view all products."
        )

    trend_source_df = (
        filtered_df[filtered_df["Product_Name"] == selected_product]
        if selected_product is not None
        else filtered_df
    )
    daily_df = compute_daily_trends(trend_source_df)
    cat_df = compute_category_revenue(filtered_df)
    top_prod_df = compute_top_products(filtered_df, top_n=10)

    rev_title = (
        f"Daily Sales Revenue Trend — {selected_product}"
        if selected_product is not None
        else "Daily Sales Revenue Trend"
    )
    units_title = (
        f"Daily Units Sold Trend — {selected_product}"
        if selected_product is not None
        else "Daily Units Sold Trend"
    )

    c_row1_col1, c_row1_col2 = st.columns(2)
    with c_row1_col1:
        fig_rev = px.line(
            daily_df,
            x="Date",
            y="Revenue",
            title=rev_title,
            markers=True,
            color_discrete_sequence=[ORANGE if selected_product else ROYAL_BLUE],
        )
        fig_rev.update_traces(
            hovertemplate="Date: %{x|%d %b %Y}<br>Revenue: $%{y:,.2f}<extra></extra>"
        )
        fig_rev.update_layout(xaxis_title="Date", yaxis_title="Total Revenue ($)")
        st.plotly_chart(apply_plotly_theme(fig_rev), width="stretch")

    with c_row1_col2:
        fig_units = px.line(
            daily_df,
            x="Date",
            y="Units_Sold",
            title=units_title,
            markers=True,
            color_discrete_sequence=[ORANGE if selected_product else TEAL],
        )
        fig_units.update_traces(
            hovertemplate="Date: %{x|%d %b %Y}<br>Units Sold: %{y:,.0f}<extra></extra>"
        )
        fig_units.update_layout(xaxis_title="Date", yaxis_title="Total Units Sold")
        st.plotly_chart(apply_plotly_theme(fig_units), width="stretch")

    c_row2_col1, c_row2_col2 = st.columns(2)
    with c_row2_col1:
        fig_cat = px.bar(
            cat_df,
            x="Category",
            y="Revenue",
            title="Revenue by Product Category",
            color="Category",
            color_discrete_sequence=CATEGORY_COLORS,
            text="Revenue",
        )
        if selected_category is not None:
            cat_colors = [
                ROYAL_BLUE if str(cat) == selected_category else "#CBD5E1"
                for cat in cat_df["Category"]
            ]
            fig_cat = px.bar(
                cat_df,
                x="Category",
                y="Revenue",
                title=f"Revenue by Product Category (Highlighted: {selected_category})",
                text="Revenue",
            )
            fig_cat.update_traces(marker_color=cat_colors)
        fig_cat.update_traces(
            texttemplate="$%{text:,.0f}",
            textposition="outside",
            hovertemplate="Category: %{x}<br>Revenue: $%{y:,.2f}<extra></extra>",
        )
        fig_cat.update_layout(
            xaxis_title="Category",
            yaxis_title="Total Revenue ($)",
            showlegend=False,
        )
        st.plotly_chart(apply_plotly_theme(fig_cat), width="stretch")

    with c_row2_col2:
        top_plot_df = top_prod_df.sort_values("Units_Sold", ascending=True)
        fig_top = px.bar(
            top_plot_df,
            x="Units_Sold",
            y="Product_Name",
            orientation="h",
            title=(
                f"Top 10 Selling Products (Selected: {selected_product})"
                if selected_product is not None
                else "Top 10 Selling Products"
            ),
            color_discrete_sequence=[ROYAL_BLUE],
            text="Units_Sold",
        )
        if selected_product is not None:
            bar_colors = [
                ORANGE if str(p) == selected_product else "#93C5FD"
                for p in top_plot_df["Product_Name"]
            ]
            fig_top.update_traces(marker_color=bar_colors)
        fig_top.update_traces(
            texttemplate="%{text:,.0f}",
            textposition="outside",
            hovertemplate="Product: %{y}<br>Units Sold: %{x:,.0f}<extra></extra>",
        )
        fig_top.update_layout(
            xaxis_title="Total Units Sold",
            yaxis_title="Product Name",
        )
        st.plotly_chart(apply_plotly_theme(fig_top), width="stretch")

    # D. Stock Overview
    st.markdown('<div class="section-title">Stock Overview</div>', unsafe_allow_html=True)
    snapshot_str = (
        stock_info["snapshot_date"].strftime("%d %b %Y")
        if stock_info["snapshot_date"] is not None
        else "N/A"
    )

    s_kpi1, s_kpi2, s_note = st.columns([1.2, 1.2, 2.6])
    with s_kpi1:
        render_kpi_card(
            "Total Stock On Hand",
            f"{stock_info['total_stock_on_hand']:,.0f}",
            f"Latest recorded snapshot ({snapshot_str}) across selected stores",
            accent_color=ROYAL_BLUE,
        )
    with s_kpi2:
        render_kpi_card(
            "Products with Low Stock",
            f"{stock_info['low_stock_count']:,}",
            "Days of cover < 2.5 days of recent demand",
            accent_color=ORANGE,
        )
    with s_note:
        st.info(
            f"**Stock-vs-Demand Rule & Snapshot Assumption:** `Stock_On_Hand` is a point-in-time inventory balance "
            f"(not additive across dates), so we take each store-product's latest non-missing snapshot (as of **{snapshot_str}**) "
            f"and sum across the selected stores. `Recent Average Demand` sums each store's trailing 14-day mean `Units_Sold`. "
            f"Products with fewer than **2.5 days of cover** (`Stock_On_Hand / Recent Average Demand < 2.5`) are flagged as **Low Stock — Restock Recommended**. "
            f"This reflects the latest historical record in the dataset, not live warehouse inventory."
        )

    if not stock_table.empty:
        st.caption(
            "Click any product row below to filter the trend charts and highlight it above (no side checkboxes needed)."
        )
        with st.container(border=True, height=420, key="row_tbl_ov_stock"):
            st.markdown(
                "**Product_ID · Product_Name (Category) — Stock On Hand | Recent Avg Demand | Status**"
            )
            for _, row in stock_table.iterrows():
                pid = str(row["Product_ID"])
                pname = str(row["Product_Name"])
                cat = str(row["Category"])
                soh = int(row["Stock_On_Hand"])
                avg_d = float(row["Recent Average Demand"])
                action = str(row["Suggested Action"])
                badge = "🔴 Low Stock" if "Restock" in action else "🟢 Adequate Cover"
                is_sel = selected_product == pname
                label = (
                    f"{pid} · {pname} ({cat})  —  "
                    f"Stock: {soh:,}  |  Avg Demand: {avg_d:.2f}/day  |  {badge}"
                )
                st.button(
                    label,
                    key=f"ov_row_btn_{pid}",
                    type="primary" if is_sel else "secondary",
                    width="stretch",
                    on_click=_select_overview_product,
                    args=(pname, cat),
                )

    # E. Business Insights
    st.markdown('<div class="section-title">Key Business Insights</div>', unsafe_allow_html=True)
    insights = compute_business_insights(filtered_df)
    i_col1, i_col2, i_col3 = st.columns(3)
    with i_col1:
        render_insight_card(
            "Best-Selling Product",
            insights["best_product"],
            f"{insights['best_product_units']:,.0f} units sold ({insights['best_product_share']:.1f}% of filtered unit volume).",
            accent_color=ROYAL_BLUE,
        )
    with i_col2:
        render_insight_card(
            "Highest-Revenue Category",
            insights["top_category"],
            f"${insights['top_category_revenue']:,.2f} revenue ({insights['top_category_share']:.1f}% of total filtered revenue).",
            accent_color=TEAL,
        )
    with i_col3:
        render_insight_card(
            "Highest-Revenue Store",
            insights["top_store"],
            f"${insights['top_store_revenue']:,.2f} revenue ({insights['top_store_share']:.1f}% of total filtered revenue).",
            accent_color=EMERALD,
        )


main()
