"""Main entrypoint for the Retail Product Demand & Stock Prediction Streamlit app."""

import streamlit as st

from utils.data_loader import (
    DatasetValidationError,
    get_active_dataset,
    load_default_dataset,
    load_uploaded_dataset,
)
from utils.ui_styles import inject_custom_css


st.set_page_config(
    page_title="StockSense",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


def _clear_prediction_session_state() -> None:
    """Reset stored prediction state when the active dataset changes."""
    for key in [
        "forecast_result",
        "forecast_selected_product",
        "forecast_selected_store",
        "forecast_selected_horizon",
    ]:
        st.session_state.pop(key, None)


def _render_sidebar_branding_and_data_controls() -> bool:
    """Render sidebar branding, navigation header, and dataset upload controls."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">StockSense</div>
                <div class="sidebar-brand-sub">Retail Analytics, Testing & ML Forecasting</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Ensure the default dataset is loaded into session_state
    try:
        active_df, quality_report, dataset_source = get_active_dataset()
    except DatasetValidationError as exc:
        st.error(f"Default dataset could not be loaded: {exc}")
        return False
    except Exception as exc:
        st.error(f"Unexpected error loading dataset: {exc}")
        return False

    with st.sidebar:
        st.markdown("---")
        st.markdown("#### Dataset Source")
        uploaded_file = st.file_uploader(
            "Upload custom CSV or Excel",
            type=["csv", "xlsx"],
            help="Upload a dataset containing the 15 required retail columns.",
            key="sidebar_dataset_uploader",
        )

        if uploaded_file is not None:
            upload_signature = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state.get("last_uploaded_signature") != upload_signature:
                try:
                    new_df, new_report = load_uploaded_dataset(
                        uploaded_file.getvalue(),
                        uploaded_file.name,
                    )
                    st.session_state["active_df"] = new_df
                    st.session_state["quality_report"] = new_report
                    st.session_state["dataset_source"] = f"Uploaded: {uploaded_file.name}"
                    st.session_state["last_uploaded_signature"] = upload_signature
                    _clear_prediction_session_state()
                    active_df, quality_report, dataset_source = (
                        new_df,
                        new_report,
                        st.session_state["dataset_source"],
                    )
                    st.success(f"Loaded {uploaded_file.name} ({len(new_df):,} rows).")
                except DatasetValidationError as exc:
                    st.error(f"Invalid dataset: {exc}")
                except Exception as exc:
                    st.error(f"Failed to read uploaded file: {exc}")

        if str(dataset_source).startswith("Uploaded:"):
            if st.button("Reset to Default Dataset", width="stretch"):
                try:
                    default_df, default_report = load_default_dataset()
                    st.session_state["active_df"] = default_df
                    st.session_state["quality_report"] = default_report
                    st.session_state["dataset_source"] = "Default Dataset (retail_demand_stock_dataset.csv)"
                    st.session_state.pop("last_uploaded_signature", None)
                    _clear_prediction_session_state()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to reload default dataset: {exc}")

        with st.expander("Dataset Summary & Quality", expanded=False):
            st.caption(f"**Source:** {dataset_source}")
            st.caption(f"**Valid Rows:** {len(active_df):,}")
            if not active_df.empty:
                min_d = active_df["Date"].min().strftime("%d %b %Y")
                max_d = active_df["Date"].max().strftime("%d %b %Y")
                st.caption(f"**Date Span:** {min_d} – {max_d}")
            missing_soh = quality_report.get("missing_values_remaining", {}).get("Stock_On_Hand", 0)
            dropped_rows = quality_report.get("invalid_date_rows_dropped", 0) + quality_report.get(
                "missing_core_rows_dropped", 0
            )
            dup_rows = quality_report.get("exact_duplicates_removed", 0)
            st.caption(f"**Dropped Invalid Rows:** {dropped_rows}")
            st.caption(f"**Duplicates Removed:** {dup_rows}")
            st.caption(f"**Missing Stock_On_Hand:** {missing_soh}")

    return True


pages = [
    st.Page(
        "pages/1_Overview_Dashboard.py",
        title="Overview Dashboard",
        icon=":material/dashboard:",
        default=True,
    ),
    st.Page(
        "pages/2_Sales_Insights_Testing.py",
        title="Sales Insights & Testing",
        icon=":material/insights:",
    ),
    st.Page(
        "pages/3_Demand_Stock_Planning.py",
        title="Demand Prediction & Stock Planning",
        icon=":material/inventory_2:",
    ),
]

dataset_ready = _render_sidebar_branding_and_data_controls()

if dataset_ready:
    current_page = st.navigation(pages, position="sidebar")
    current_page.run()
else:
    st.stop()
