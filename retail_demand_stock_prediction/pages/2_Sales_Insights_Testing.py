"""Page 2: Sales Insights & Hypothesis Testing (merged, zero duplicate charts)."""

from __future__ import annotations

import html
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from utils.analytics import (
    compute_correlation_matrix,
    compute_descriptive_statistics,
    compute_monthly_revenue_trend,
    compute_promotion_comparison,
    compute_sales_analysis_kpis,
    compute_store_performance,
)
from utils.data_loader import get_active_dataset
from utils.preprocessing import apply_filters, get_filter_options
from utils.statistical_tests import (
    ALPHA,
    build_test_summary_table,
    run_one_way_anova,
    run_pearson_correlation,
    run_welch_t_test,
)
from utils.ui_styles import (
    AMBER,
    CATEGORY_COLORS,
    EMERALD,
    ORANGE,
    ROYAL_BLUE,
    SKY_BLUE,
    TEAL,
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
)


def _toggle_dist_stat(metric: str, stat_name: str) -> None:
    """Select or toggle a descriptive statistic row to mark on the distribution chart."""
    cur_m = st.session_state.get("si_dist_metric")
    cur_s = st.session_state.get("si_dist_stat")
    if cur_m == metric and cur_s == stat_name:
        st.session_state["si_dist_metric"] = "Revenue"
        st.session_state["si_dist_stat"] = None
    else:
        st.session_state["si_dist_metric"] = metric
        st.session_state["si_dist_stat"] = stat_name


def _reset_dist_chart() -> None:
    """Reset distribution chart back to default Revenue Distribution."""
    st.session_state["si_dist_metric"] = "Revenue"
    st.session_state["si_dist_stat"] = None


def _toggle_promo_group(group_label: str) -> None:
    """Toggle selected promotion group for the Test 1 box plot."""
    if st.session_state.get("si_selected_promo_group") == group_label:
        st.session_state["si_selected_promo_group"] = None
    else:
        st.session_state["si_selected_promo_group"] = group_label


def _reset_promo_chart() -> None:
    """Reset Test 1 box plot selection."""
    st.session_state["si_selected_promo_group"] = None


def _toggle_anova_category(cat_name: str) -> None:
    """Toggle selected product category for the Test 2 ANOVA bar chart."""
    if st.session_state.get("si_selected_anova_cat") == cat_name:
        st.session_state["si_selected_anova_cat"] = None
    else:
        st.session_state["si_selected_anova_cat"] = cat_name


def _reset_anova_chart() -> None:
    """Reset Test 2 ANOVA bar chart selection."""
    st.session_state["si_selected_anova_cat"] = None


def _render_result_card(
    title: str,
    significant: bool,
    metrics_pairs: list[tuple[str, str]],
    decision: str,
    explanation: str,
) -> None:
    """Render a clean statistical result card with plain-English takeaway."""
    badge_cls = "badge-sig" if significant else "badge-nonsig"
    badge_text = "Significant (p < 0.05)" if significant else "Not Significant (p >= 0.05)"
    metrics_html = "".join(
        f"<div style='display:inline-block; margin-right:1.4rem; margin-bottom:0.35rem;'>"
        f"<span style='font-size:0.78rem; color:#64748B; text-transform:uppercase; font-weight:600;'>{html.escape(k)}: </span>"
        f"<span style='font-size:0.96rem; color:#0F172A; font-weight:700;'>{html.escape(v)}</span>"
        f"</div>"
        for k, v in metrics_pairs
    )
    st.markdown(
        f"""
        <div class="stat-result-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.6rem;">
                <span style="font-size:1.0rem; font-weight:700; color:#0F172A;">{html.escape(title)}</span>
                <span class="{badge_cls}">{html.escape(badge_text)}</span>
            </div>
            <div style="margin-bottom:0.5rem;">{metrics_html}</div>
            <div style="font-size:0.86rem; color:#1E293B; margin-bottom:0.3rem;"><strong>Decision:</strong> {html.escape(decision)}</div>
            <div style="font-size:0.86rem; color:#475569; line-height:1.45;">{html.escape(explanation)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the merged Sales Insights & Testing page without repeated Page 1 charts."""
    render_page_header(
        "Sales Insights & Testing",
        "Analyze pricing, promotions, store performance, descriptive statistics, and hypothesis tests.",
    )

    df, _, _ = get_active_dataset()
    options = get_filter_options(df)

    default_date_range = (options["min_date"], options["max_date"])
    default_stores = list(options["stores"])
    default_categories = list(options["categories"])
    default_products = list(options["products"])

    def _reset_filters() -> None:
        st.session_state["si_date_range"] = default_date_range
        st.session_state["si_stores"] = default_stores
        st.session_state["si_categories"] = default_categories
        st.session_state["si_products"] = default_products

    if "si_date_range" not in st.session_state:
        st.session_state["si_date_range"] = default_date_range
    if "si_stores" not in st.session_state:
        st.session_state["si_stores"] = default_stores
    if "si_categories" not in st.session_state:
        st.session_state["si_categories"] = default_categories
    if "si_products" not in st.session_state:
        st.session_state["si_products"] = default_products

    with st.container(border=True):
        r1_c1, r1_c2, r1_c3 = st.columns([1.4, 1.3, 1.3])
        with r1_c1:
            selected_dates = st.date_input(
                "Date Range",
                min_value=options["min_date"],
                max_value=options["max_date"],
                key="si_date_range",
            )
        with r1_c2:
            selected_stores = st.multiselect(
                "Store_ID",
                options=options["stores"],
                key="si_stores",
            )
        with r1_c3:
            selected_categories = st.multiselect(
                "Category",
                options=options["categories"],
                key="si_categories",
            )

        r2_c1, r2_c2 = st.columns([4.0, 1.0])
        with r2_c1:
            selected_products = st.multiselect(
                "Product_Name",
                options=options["products"],
                key="si_products",
            )
        with r2_c2:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Reset Filters",
                key="si_reset_btn",
                on_click=_reset_filters,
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
        products=selected_products,
    )

    if filtered_df.empty:
        st.warning("No records match the selected filters. Adjust or reset filters to continue.")
        return

    # Non-duplicated KPI row (Total Revenue & Total Units live on Overview Dashboard)
    kpis = compute_sales_analysis_kpis(filtered_df)
    promo_df = compute_promotion_comparison(filtered_df)
    promo_map = dict(zip(promo_df["Promotion_Label"], promo_df["Avg_Units_Sold"]))
    if "Yes" in promo_map and "No" in promo_map and promo_map["No"] > 0:
        lift_pct = ((promo_map["Yes"] - promo_map["No"]) / promo_map["No"]) * 100.0
        lift_str = f"{lift_pct:+.1f}%"
        lift_sub = f"Yes: {promo_map['Yes']:.1f} vs No: {promo_map['No']:.1f} units"
    else:
        lift_str = "N/A"
        lift_sub = "Need both promo & non-promo rows"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Average Unit Price",
            f"${kpis['avg_unit_price']:,.2f}",
            "Mean Unit_Price across records",
            accent_color=ROYAL_BLUE,
        )
    with k2:
        render_kpi_card(
            "Average Discount",
            f"{kpis['avg_discount_pct']:,.2f}%",
            "Mean Discount_Percent across records",
            accent_color=ORANGE,
        )
    with k3:
        render_kpi_card(
            "Promo Demand Lift",
            lift_str,
            lift_sub,
            accent_color=EMERALD,
        )
    with k4:
        render_kpi_card(
            "Records Analyzed",
            f"{len(filtered_df):,}",
            "Filtered store-product-day rows",
            accent_color=TEAL,
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    tab_patterns, tab_testing = st.tabs(["Sales Patterns & Summary", "Hypothesis Testing (SciPy)"])

    # ------------------------------------------------------------------
    # TAB 1: SALES PATTERNS, DESCRIPTIVE STATS & CORRELATION
    # ------------------------------------------------------------------
    with tab_patterns:
        monthly_df = compute_monthly_revenue_trend(filtered_df)
        store_df = compute_store_performance(filtered_df)

        # Precompute Descriptive Statistics so table clicks dynamically update the Distribution chart
        rev_stats_df = compute_descriptive_statistics(filtered_df, "Revenue")
        units_stats_df = compute_descriptive_statistics(filtered_df, "Units_Sold")

        rev_stats_df["Formatted"] = rev_stats_df.apply(
            lambda r: (
                f"{int(r['Value']):,}"
                if r["Statistic"] == "Count"
                else (
                    f"{r['Value']:,.2f}"
                    if r["Statistic"] == "Variance"
                    else f"${r['Value']:,.2f}"
                )
            ),
            axis=1,
        )
        units_stats_df["Formatted"] = units_stats_df.apply(
            lambda r: (
                f"{int(r['Value']):,}"
                if r["Statistic"] == "Count"
                else f"{r['Value']:,.2f}"
            ),
            axis=1,
        )

        # Read active clickable row selection from session_state
        dist_metric = st.session_state.get("si_dist_metric", "Revenue")
        active_stat_name = st.session_state.get("si_dist_stat")
        target_stats_df = units_stats_df if dist_metric == "Units_Sold" else rev_stats_df

        selected_stat_row = None
        if active_stat_name is not None:
            matched = target_stats_df[target_stats_df["Statistic"] == active_stat_name]
            if not matched.empty:
                selected_stat_row = matched.iloc[0]

        c1, c2 = st.columns(2)
        with c1:
            fig_monthly = px.line(
                monthly_df,
                x="Month_Label",
                y="Revenue",
                title="Monthly Revenue Trend",
                markers=True,
                color_discrete_sequence=[ROYAL_BLUE],
            )
            fig_monthly.update_traces(
                hovertemplate="Month: %{x}<br>Revenue: $%{y:,.2f}<extra></extra>"
            )
            fig_monthly.update_layout(xaxis_title="Month", yaxis_title="Total Revenue ($)")
            st.plotly_chart(apply_plotly_theme(fig_monthly), width="stretch")

        with c2:
            fig_store = px.bar(
                store_df,
                x="Store_ID",
                y="Revenue",
                title="Store Performance (Total Revenue)",
                color_discrete_sequence=[AMBER],
                text="Revenue",
            )
            fig_store.update_traces(
                texttemplate="$%{text:,.0f}",
                textposition="outside",
                hovertemplate="Store: %{x}<br>Revenue: $%{y:,.2f}<extra></extra>",
            )
            fig_store.update_layout(xaxis_title="Store_ID", yaxis_title="Total Revenue ($)")
            st.plotly_chart(apply_plotly_theme(fig_store), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            is_units_dist = dist_metric == "Units_Sold"
            x_col = "Units_Sold" if is_units_dist else "Revenue"
            x_label = "Units Sold" if is_units_dist else "Revenue ($)"
            hist_color = TEAL if is_units_dist else SKY_BLUE
            dist_title = (
                "Units Sold Distribution (Record-Level)"
                if is_units_dist
                else "Revenue Distribution (Record-Level)"
            )
            if selected_stat_row is not None:
                dist_title = f"{dist_title} — Highlight: {selected_stat_row['Statistic']}"

            fig_hist = px.histogram(
                filtered_df,
                x=x_col,
                nbins=35,
                title=dist_title,
                color_discrete_sequence=[hist_color],
            )
            fig_hist.update_traces(
                marker_line_color="#FFFFFF",
                marker_line_width=0.8,
                hovertemplate=(
                    "Units Sold Bin: %{x:,.1f}<br>Frequency: %{y:,}<extra></extra>"
                    if is_units_dist
                    else "Revenue Bin: $%{x:,.2f}<br>Frequency: %{y:,}<extra></extra>"
                ),
            )

            if selected_stat_row is not None:
                stat_label = str(selected_stat_row["Statistic"])
                stat_val = float(selected_stat_row["Value"])
                stat_fmt = str(selected_stat_row["Formatted"])
                active_table = units_stats_df if is_units_dist else rev_stats_df
                mean_val = float(
                    active_table.loc[active_table["Statistic"] == "Mean", "Value"].iloc[0]
                )
                sd_val = float(
                    active_table.loc[
                        active_table["Statistic"] == "Standard Deviation", "Value"
                    ].iloc[0]
                )

                if stat_label in {"Mean", "Median", "Mode", "Minimum", "Maximum"}:
                    fig_hist.add_vline(
                        x=stat_val,
                        line_color=ORANGE,
                        line_width=3,
                        line_dash="dash",
                        annotation_text=f"{stat_label}: {stat_fmt}",
                        annotation_position="top",
                        annotation_font=dict(color="#9A3412", size=12),
                        annotation_bgcolor="#FFEDD5",
                    )
                elif stat_label in {"Standard Deviation", "Variance"}:
                    low_b = max(0.0, mean_val - sd_val)
                    high_b = mean_val + sd_val
                    fig_hist.add_vrect(
                        x0=low_b,
                        x1=high_b,
                        fillcolor="rgba(249, 115, 22, 0.18)",
                        line_width=0,
                    )
                    fig_hist.add_vline(
                        x=mean_val,
                        line_color=ORANGE,
                        line_width=2.5,
                        line_dash="dash",
                        annotation_text=f"Mean ± 1 SD ({stat_label}: {stat_fmt})",
                        annotation_position="top",
                        annotation_font=dict(color="#9A3412", size=12),
                        annotation_bgcolor="#FFEDD5",
                    )
                else:
                    fig_hist.add_vline(
                        x=mean_val,
                        line_color=ORANGE,
                        line_width=2,
                        line_dash="dot",
                    )
                    fig_hist.add_annotation(
                        x=0.98,
                        y=0.95,
                        xref="paper",
                        yref="paper",
                        text=f"{stat_label}: {stat_fmt}",
                        showarrow=False,
                        xanchor="right",
                        font=dict(color="#9A3412", size=12),
                        bgcolor="#FFEDD5",
                        bordercolor=ORANGE,
                        borderwidth=1,
                    )

            fig_hist.update_layout(xaxis_title=x_label, yaxis_title="Frequency (Records)")
            st.plotly_chart(apply_plotly_theme(fig_hist), width="stretch")

        with c4:
            fig_promo = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Average Units Sold", "Average Revenue ($)"),
                horizontal_spacing=0.14,
            )
            promo_labels = promo_df["Promotion_Label"].tolist()
            fig_promo.add_trace(
                go.Bar(
                    x=promo_labels,
                    y=promo_df["Avg_Units_Sold"],
                    marker_color=[ROYAL_BLUE if lbl == "Yes" else "#64748B" for lbl in promo_labels],
                    text=[f"{v:.2f}" for v in promo_df["Avg_Units_Sold"]],
                    textposition="outside",
                    hovertemplate="Promotion: %{x}<br>Avg Units Sold: %{y:.2f}<extra></extra>",
                ),
                row=1,
                col=1,
            )
            fig_promo.add_trace(
                go.Bar(
                    x=promo_labels,
                    y=promo_df["Avg_Revenue"],
                    marker_color=[EMERALD if lbl == "Yes" else "#94A3B8" for lbl in promo_labels],
                    text=[f"${v:,.0f}" for v in promo_df["Avg_Revenue"]],
                    textposition="outside",
                    hovertemplate="Promotion: %{x}<br>Avg Revenue: $%{y:,.2f}<extra></extra>",
                ),
                row=1,
                col=2,
            )
            fig_promo.update_layout(
                title="Promotion vs Non-Promotion Comparison",
                showlegend=False,
            )
            fig_promo.update_xaxes(title_text="Promotion", row=1, col=1)
            fig_promo.update_xaxes(title_text="Promotion", row=1, col=2)
            fig_promo.update_yaxes(title_text="Avg Units Sold", row=1, col=1)
            fig_promo.update_yaxes(title_text="Avg Revenue ($)", row=1, col=2)
            st.plotly_chart(apply_plotly_theme(fig_promo), width="stretch")

        desc_title_col, desc_reset_col = st.columns([5.0, 1.0])
        with desc_title_col:
            st.markdown('<div class="section-title">Descriptive Statistics</div>', unsafe_allow_html=True)
        with desc_reset_col:
            st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Reset Chart",
                key="si_reset_dist_btn",
                on_click=_reset_dist_chart,
                width="stretch",
                disabled=(selected_stat_row is None),
            )
        st.caption(
            "Click any row button in **Revenue Statistics** or **Units Sold Statistics** below to dynamically switch and mark that value on the Distribution chart above."
        )

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            st.subheader("Revenue Statistics")
            with st.container(border=True, key="row_tbl_si_rev"):
                for _, row in rev_stats_df.iterrows():
                    s_name = str(row["Statistic"])
                    s_fmt = str(row["Formatted"])
                    is_sel = dist_metric == "Revenue" and active_stat_name == s_name
                    st.button(
                        f"**{s_name}**  —  {s_fmt}",
                        key=f"si_rev_btn_{s_name}",
                        type="primary" if is_sel else "secondary",
                        width="stretch",
                        on_click=_toggle_dist_stat,
                        args=("Revenue", s_name),
                    )
        with s_col2:
            st.subheader("Units Sold Statistics")
            with st.container(border=True, key="row_tbl_si_units"):
                for _, row in units_stats_df.iterrows():
                    s_name = str(row["Statistic"])
                    s_fmt = str(row["Formatted"])
                    is_sel = dist_metric == "Units_Sold" and active_stat_name == s_name
                    st.button(
                        f"**{s_name}**  —  {s_fmt}",
                        key=f"si_units_btn_{s_name}",
                        type="primary" if is_sel else "secondary",
                        width="stretch",
                        on_click=_toggle_dist_stat,
                        args=("Units_Sold", s_name),
                    )

        st.markdown('<div class="section-title">Correlation Heatmap</div>', unsafe_allow_html=True)
        corr_matrix = compute_correlation_matrix(filtered_df)
        if corr_matrix.empty:
            st.warning("Not enough valid numeric records to compute correlations.")
        else:
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=".2f",
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu",
                aspect="auto",
                title="Pearson Correlation Heatmap (-1 to +1)",
            )
            fig_corr.update_layout(
                coloraxis_colorbar=dict(title="r"),
                xaxis_title="Feature",
                yaxis_title="Feature",
            )
            st.plotly_chart(apply_plotly_theme(fig_corr, height=440), width="stretch")
            st.info(
                "**Reading the Heatmap:** Values near `+1` move together positively; values near `-1` move inversely; "
                "values near `0` show weak linear association. **Correlation does not prove causation.**"
            )

    # ------------------------------------------------------------------
    # TAB 2: STATISTICAL HYPOTHESIS TESTING
    # ------------------------------------------------------------------
    with tab_testing:
        st.info(
            f"**Significance Level (Alpha = {ALPHA:.2f}):** A `p-value < 0.05` rejects the null hypothesis (no difference / no linear relationship). "
            "Statistical significance highlights differences in observed records — it **does not prove causation**."
        )

        t_res = run_welch_t_test(filtered_df, alpha=ALPHA)
        anova_res = run_one_way_anova(filtered_df, alpha=ALPHA)
        corr_res = run_pearson_correlation(filtered_df, alpha=ALPHA)

        # Test 1: Welch's T-Test
        st.markdown(
            '<div class="section-title">Test 1: Welch\'s T-Test — Promotion vs Non-Promotion Demand</div>',
            unsafe_allow_html=True,
        )
        if not t_res["valid"]:
            st.warning(f"Welch's T-Test could not be run: {t_res['error']}")
        else:
            selected_promo_group = st.session_state.get("si_selected_promo_group")
            tc1, tc2 = st.columns([1.3, 1.0])
            with tc1:
                promo_colors = (
                    {
                        "Yes": ORANGE if selected_promo_group == "Yes" else "#CBD5E1",
                        "No": ORANGE if selected_promo_group == "No" else "#CBD5E1",
                    }
                    if selected_promo_group is not None
                    else {"Yes": ROYAL_BLUE, "No": "#64748B"}
                )
                fig_box = px.box(
                    filtered_df.dropna(subset=["Units_Sold", "Promotion_Label"]),
                    x="Promotion_Label",
                    y="Units_Sold",
                    color="Promotion_Label",
                    title=(
                        f"Units Sold Distribution (Highlighted: Promotion = {selected_promo_group})"
                        if selected_promo_group
                        else "Units Sold Distribution by Promotion Status"
                    ),
                    color_discrete_map=promo_colors,
                    category_orders={"Promotion_Label": ["Yes", "No"]},
                )
                fig_box.update_layout(
                    xaxis_title="Promotion Status",
                    yaxis_title="Units Sold",
                    showlegend=False,
                )
                st.plotly_chart(apply_plotly_theme(fig_box, height=350), width="stretch")
            with tc2:
                h_col, r_col = st.columns([3.0, 1.2])
                with h_col:
                    st.caption("Click a group button below to highlight it on the box plot:")
                with r_col:
                    st.button(
                        "Reset",
                        key="si_reset_promo_btn",
                        on_click=_reset_promo_chart,
                        width="stretch",
                        disabled=(selected_promo_group is None),
                    )
                with st.container(border=True, key="row_tbl_si_promo"):
                    st.button(
                        f"**Promotion = Yes**  —  n: {t_res['n_yes']:,} | Mean: {t_res['mean_yes']:.2f} | SD: {t_res['std_yes']:.2f}",
                        key="si_promo_yes_btn",
                        type="primary" if selected_promo_group == "Yes" else "secondary",
                        width="stretch",
                        on_click=_toggle_promo_group,
                        args=("Yes",),
                    )
                    st.button(
                        f"**Promotion = No**  —  n: {t_res['n_no']:,} | Mean: {t_res['mean_no']:.2f} | SD: {t_res['std_no']:.2f}",
                        key="si_promo_no_btn",
                        type="primary" if selected_promo_group == "No" else "secondary",
                        width="stretch",
                        on_click=_toggle_promo_group,
                        args=("No",),
                    )
                _render_result_card(
                    title=f"Welch's T-Test: {t_res['result_label']}",
                    significant=t_res["significant"],
                    metrics_pairs=[
                        ("T-statistic", f"{t_res['t_stat']:.4f}"),
                        ("P-value", f"{t_res['p_value']:.4f}"),
                    ],
                    decision=t_res["decision"],
                    explanation=t_res["interpretation"],
                )

        # Test 2: One-Way ANOVA
        st.markdown(
            '<div class="section-title">Test 2: One-Way ANOVA — Demand Across Product Categories</div>',
            unsafe_allow_html=True,
        )
        if not anova_res["valid"]:
            st.warning(f"One-Way ANOVA could not be run: {anova_res['error']}")
        else:
            ac1, ac2 = st.columns([1.3, 1.0])
            cat_summary = anova_res["category_summary"]
            selected_anova_cat = st.session_state.get("si_selected_anova_cat")
            if selected_anova_cat and selected_anova_cat not in set(cat_summary["Category"].astype(str)):
                selected_anova_cat = None
                st.session_state["si_selected_anova_cat"] = None
            with ac1:
                if selected_anova_cat is not None:
                    anova_colors = [
                        ORANGE if str(c) == selected_anova_cat else "#CBD5E1"
                        for c in cat_summary["Category"]
                    ]
                    fig_anova = px.bar(
                        cat_summary,
                        x="Category",
                        y="Mean_Units_Sold",
                        error_y="CI_95",
                        title=f"Mean Units Sold by Category (Highlighted: {selected_anova_cat})",
                    )
                    fig_anova.update_traces(marker_color=anova_colors)
                else:
                    fig_anova = px.bar(
                        cat_summary,
                        x="Category",
                        y="Mean_Units_Sold",
                        error_y="CI_95",
                        color="Category",
                        color_discrete_sequence=CATEGORY_COLORS,
                        title="Mean Units Sold by Category (with 95% Confidence Intervals)",
                    )
                fig_anova.update_layout(
                    xaxis_title="Category",
                    yaxis_title="Mean Units Sold",
                    showlegend=False,
                )
                st.plotly_chart(apply_plotly_theme(fig_anova, height=360), width="stretch")
            with ac2:
                h_col, r_col = st.columns([3.0, 1.2])
                with h_col:
                    st.caption("Click a category button below to highlight it on the chart:")
                with r_col:
                    st.button(
                        "Reset",
                        key="si_reset_anova_btn",
                        on_click=_reset_anova_chart,
                        width="stretch",
                        disabled=(selected_anova_cat is None),
                    )
                with st.container(border=True, key="row_tbl_si_anova"):
                    for _, row in cat_summary.iterrows():
                        cname = str(row["Category"])
                        n_val = int(row["Sample_Size"])
                        mean_v = float(row["Mean_Units_Sold"])
                        ci_v = float(row["CI_95"])
                        st.button(
                            f"**{cname}**  —  n: {n_val:,} | Mean: {mean_v:.2f} | 95% CI: ±{ci_v:.2f}",
                            key=f"si_anova_btn_{cname}",
                            type="primary" if selected_anova_cat == cname else "secondary",
                            width="stretch",
                            on_click=_toggle_anova_category,
                            args=(cname,),
                        )
                _render_result_card(
                    title=f"One-Way ANOVA: {anova_res['result_label']}",
                    significant=anova_res["significant"],
                    metrics_pairs=[
                        ("F-statistic", f"{anova_res['f_stat']:.4f}"),
                        ("P-value", f"{anova_res['p_value']:.4f}"),
                    ],
                    decision=anova_res["decision"],
                    explanation=anova_res["interpretation"],
                )

        # Test 3: Pearson Correlation
        st.markdown(
            '<div class="section-title">Test 3: Pearson Correlation — Discount vs Product Demand</div>',
            unsafe_allow_html=True,
        )
        if not corr_res["valid"]:
            st.warning(f"Pearson Correlation could not be run: {corr_res['error']}")
        else:
            pc1, pc2 = st.columns([1.3, 1.0])
            valid_df = corr_res["valid_df"]
            with pc1:
                plot_df = (
                    valid_df.sample(n=5000, random_state=42)
                    if len(valid_df) > 5000
                    else valid_df
                )
                fig_scatter = px.scatter(
                    plot_df,
                    x="Discount_Percent",
                    y="Units_Sold",
                    opacity=0.45,
                    title="Discount_Percent vs Units_Sold (with Linear Trend Line)",
                    color_discrete_sequence=[TEAL],
                )
                x_line = np.linspace(
                    float(valid_df["Discount_Percent"].min()),
                    float(valid_df["Discount_Percent"].max()),
                    50,
                )
                y_line = corr_res["slope"] * x_line + corr_res["intercept"]
                fig_scatter.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=y_line,
                        mode="lines",
                        name="Linear Trend Line",
                        line=dict(color=ORANGE, width=3),
                    )
                )
                fig_scatter.update_layout(
                    xaxis_title="Discount_Percent (%)",
                    yaxis_title="Units_Sold",
                )
                st.plotly_chart(apply_plotly_theme(fig_scatter, height=360), width="stretch")
            with pc2:
                _render_result_card(
                    title=f"Pearson Correlation: {corr_res['result_label']}",
                    significant=corr_res["significant"],
                    metrics_pairs=[
                        ("Correlation (r)", f"{corr_res['r']:.4f}"),
                        ("P-value", f"{corr_res['p_value']:.4f}"),
                        ("Observations (n)", f"{corr_res['n']:,}"),
                    ],
                    decision=corr_res["decision"],
                    explanation=corr_res["conclusion"],
                )

        # Overall Summary Table
        st.markdown('<div class="section-title">Overall Test Summary</div>', unsafe_allow_html=True)
        summary_df = build_test_summary_table(t_res, anova_res, corr_res)
        st.dataframe(summary_df, width="stretch", hide_index=True)


main()
