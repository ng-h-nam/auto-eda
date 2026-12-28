"""Streamlit Web UI for Dataset Inspector & Auto-EDA mini."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from core.advisor import generate_recommendations
from core.loader import DatasetLoadError, load_csv
from core.profiler import classify_columns, get_missing_report, get_overview
from core.reporter import generate_markdown_report
from core.stats import (
    categorical_summary,
    compute_correlation,
    detect_outliers,
    numeric_summary,
)

SAMPLE_CSV_PATH = Path("sample_data/titanic.csv")
PLOT_SAMPLE_SIZE = 10_000

st.set_page_config(
    page_title="Auto-EDA Mini",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def cached_load_csv(raw_bytes: bytes, filename: str) -> tuple[pd.DataFrame, dict]:
    """Load CSV bytes safely with caching."""
    buffer = BytesIO(raw_bytes)
    buffer.name = filename
    return load_csv(buffer)


@st.cache_data(show_spinner=False)
def cached_analyze(
    df: pd.DataFrame,
    outlier_method: str,
    corr_method: str,
    target_col: str | None,
) -> dict:
    """Run profiling, statistics, and advisor rules with caching."""
    overview = get_overview(df)
    col_types = classify_columns(df)
    missing_df = get_missing_report(df)

    num_cols = col_types["numeric"]
    cat_cols = col_types["categorical"]

    num_sum = numeric_summary(df, num_cols)
    cat_sum = categorical_summary(df, cat_cols)
    outliers_df = detect_outliers(df, num_cols, method=outlier_method)
    corr_matrix, high_corr_pairs = compute_correlation(
        df, num_cols, method=corr_method, threshold=0.8
    )

    target_series = df[target_col] if target_col and target_col in df.columns else None
    tips = generate_recommendations(
        overview=overview,
        col_types=col_types,
        missing_df=missing_df,
        num_summary=num_sum,
        cat_summary=cat_sum,
        outliers_df=outliers_df,
        high_corr_pairs=high_corr_pairs,
        target_series=target_series,
    )

    return {
        "overview": overview,
        "col_types": col_types,
        "missing_df": missing_df,
        "num_sum": num_sum,
        "cat_sum": cat_sum,
        "outliers_df": outliers_df,
        "corr_matrix": corr_matrix,
        "high_corr_pairs": high_corr_pairs,
        "tips": tips,
    }

st.title("📊 Dataset Inspector & Auto-EDA Mini")
st.caption("Upload a CSV file to inspect schema, missing values, distributions, outliers, correlations, and preprocessing tips.")

# --- Sidebar: Data input & controls ---
with st.sidebar:
    st.header("1. Data Source")
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if "use_sample" not in st.session_state:
        st.session_state.use_sample = False

    if st.button("Load sample dataset (Titanic)", use_container_width=True):
        st.session_state.use_sample = True

    if uploaded_file is not None:
        st.session_state.use_sample = False

    st.divider()
    st.header("2. Analysis Settings")
    outlier_method = st.selectbox("Outlier detection method", ["iqr", "zscore"], index=0)
    corr_method = st.selectbox("Correlation method", ["pearson", "spearman"], index=0)

# --- Resolve raw bytes from upload or sample file ---
raw_bytes: bytes | None = None
filename = ""

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name
elif st.session_state.use_sample:
    if SAMPLE_CSV_PATH.exists():
        raw_bytes = SAMPLE_CSV_PATH.read_bytes()
        filename = SAMPLE_CSV_PATH.name
    else:
        st.error(f"Sample file not found at `{SAMPLE_CSV_PATH}`.")
        st.stop()

if raw_bytes is None:
    st.info("Upload a CSV file or click **Load sample dataset** in the sidebar to begin.")
    st.stop()

try:
    df, meta = cached_load_csv(raw_bytes, filename)
except DatasetLoadError as exc:
    st.error(f"Failed to load CSV: {exc}")
    st.stop()

if meta.get("is_large_file"):
    st.warning(f"Large file detected ({meta['size_mb']} MB). Charts may sample up to {PLOT_SAMPLE_SIZE:,} rows for speed.")

# Optional target column selector (placed in sidebar after loading columns)
with st.sidebar:
    target_options = ["(None)"] + list(df.columns)
    selected_target = st.selectbox("Target column (optional)", target_options, index=0)
    target_col = None if selected_target == "(None)" else selected_target

results = cached_analyze(df, outlier_method, corr_method, target_col)
overview = results["overview"]
col_types = results["col_types"]
missing_df = results["missing_df"]
num_sum = results["num_sum"]
cat_sum = results["cat_sum"]
outliers_df = results["outliers_df"]
corr_matrix = results["corr_matrix"]
high_corr_pairs = results["high_corr_pairs"]
tips = results["tips"]

# Sample rows only for heavy interactive plots
plot_df = df.sample(PLOT_SAMPLE_SIZE, random_state=42) if len(df) > PLOT_SAMPLE_SIZE else df

tab_overview, tab_missing, tab_dist, tab_corr, tab_advisor = st.tabs(
    ["Overview", "Missing & Duplicates", "Distributions", "Correlations", "Advisor"]
)

# --- Tab 1: Overview ---
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{overview['rows']:,}")
    c2.metric("Columns", f"{overview['columns']:,}")
    c3.metric("Missing Cells", f"{overview['missing_pct']:.2f}%", f"{overview['missing_cells']:,} cells")
    c4.metric("Duplicate Rows", f"{overview['duplicate_rows']:,}", f"{overview['duplicate_pct']:.2f}%")

    st.caption(
        f"File: **{meta['filename']}** ({meta['size_mb']} MB | "
        f"encoding: `{meta['encoding']}` | delimiter: `{repr(meta['delimiter'])}` | "
        f"RAM: {overview['memory_mb']} MB)"
    )

    st.subheader("Column Role Summary")
    role_counts = pd.DataFrame(
        [
            {"Role": "Numeric", "Count": len(col_types["numeric"]), "Columns": ", ".join(col_types["numeric"]) or "-"},
            {"Role": "Categorical", "Count": len(col_types["categorical"]), "Columns": ", ".join(col_types["categorical"]) or "-"},
            {"Role": "Datetime", "Count": len(col_types["datetime"]), "Columns": ", ".join(col_types["datetime"]) or "-"},
            {"Role": "Constant", "Count": len(col_types["constant"]), "Columns": ", ".join(col_types["constant"]) or "-"},
            {"Role": "ID-like", "Count": len(col_types["id_like"]), "Columns": ", ".join(col_types["id_like"]) or "-"},
        ]
    )
    st.dataframe(role_counts, use_container_width=True, hide_index=True)

    st.subheader("Data Preview (first 10 rows)")
    st.dataframe(df.head(10), use_container_width=True)

# --- Tab 2: Missing & Duplicates ---
with tab_missing:
    missing_only = missing_df[missing_df["missing_count"] > 0]
    if missing_only.empty:
        st.success("No missing values detected in any column.")
    else:
        fig_missing = px.bar(
            missing_only.sort_values("missing_pct", ascending=True),
            x="missing_pct",
            y="column",
            orientation="h",
            color="status",
            color_discrete_map={"Critical": "#d62728", "Warning": "#ff7f0e", "OK": "#2ca02c"},
            labels={"missing_pct": "Missing (%)", "column": "Column"},
            title="Missing Percentage by Column",
        )
        st.plotly_chart(fig_missing, use_container_width=True)

    st.subheader("Detailed Schema & Missing Table")
    st.dataframe(missing_df, use_container_width=True, hide_index=True)

# --- Tab 3: Distributions ---
with tab_dist:
    selected_col = st.selectbox("Select a column to inspect", list(df.columns))

    if selected_col in col_types["numeric"]:
        left, right = st.columns(2)
        with left:
            fig_hist = px.histogram(
                plot_df, x=selected_col, nbins=30, title=f"Histogram: {selected_col}"
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        with right:
            fig_box = px.box(
                plot_df, y=selected_col, title=f"Boxplot: {selected_col}"
            )
            st.plotly_chart(fig_box, use_container_width=True)

        if not num_sum.empty:
            st.subheader("Numeric Summary")
            st.dataframe(
                num_sum[num_sum["column"] == selected_col],
                use_container_width=True,
                hide_index=True,
            )

        if not outliers_df.empty:
            st.subheader(f"Outliers ({outlier_method.upper()})")
            st.dataframe(
                outliers_df[outliers_df["column"] == selected_col],
                use_container_width=True,
                hide_index=True,
            )

    elif selected_col in cat_sum:
        info = cat_sum[selected_col]
        st.caption(
            f"Cardinality: **{info['cardinality']}** unique values | "
            f"Mode: **{info['mode']}** ({info['mode_pct']}%)"
        )
        fig_bar = px.bar(
            info["top_values"],
            x="value",
            y="count",
            text="pct",
            title=f"Top Values: {selected_col}",
            labels={"value": selected_col, "count": "Count"},
        )
        fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info(f"Column `{selected_col}` is constant, datetime, or empty.")

    # Optional target distribution preview
    if target_col is not None:
        st.divider()
        st.subheader(f"Target Column Distribution: `{target_col}`")
        target_series = df[target_col].dropna()
        if not target_series.empty and target_series.nunique() <= 20:
            vc = target_series.value_counts().reset_index()
            vc.columns = ["class", "count"]
            fig_target = px.bar(vc, x="class", y="count", title=f"Class Balance: {target_col}")
            st.plotly_chart(fig_target, use_container_width=True)
        elif not target_series.empty:
            fig_target = px.histogram(plot_df, x=target_col, title=f"Target Histogram: {target_col}")
            st.plotly_chart(fig_target, use_container_width=True)

# --- Tab 4: Correlations ---
with tab_corr:
    if corr_matrix.empty:
        st.info("Need at least 2 numeric columns to compute a correlation matrix.")
    else:
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title=f"{corr_method.capitalize()} Correlation Heatmap",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        st.subheader("Strongly Correlated Pairs (|r| >= 0.8)")
        if high_corr_pairs:
            st.dataframe(pd.DataFrame(high_corr_pairs), use_container_width=True, hide_index=True)
        else:
            st.success(f"No pairs with |r| >= 0.8 found using {corr_method}.")

# --- Tab 5: Preprocessing Advisor ---
with tab_advisor:
    if not tips:
        st.success("No major preprocessing issues detected!")
    else:
        all_tip_cols = ["All"] + sorted({tip["column"] for tip in tips})
        filter_col = st.selectbox("Filter by column", all_tip_cols, index=0)

        filtered_tips = tips if filter_col == "All" else [t for t in tips if t["column"] == filter_col]
        st.caption(f"Showing **{len(filtered_tips)}** recommendation(s).")

        for tip in filtered_tips:
            msg = f"**[{tip['severity']}] `{tip['column']}`** — {tip['issue']}\n\n*Suggestion:* {tip['suggestion']}"
            if tip["severity"] == "Critical":
                st.error(msg)
            elif tip["severity"] == "Warning":
                st.warning(msg)
            else:
                st.info(msg)

report_md = generate_markdown_report(
    meta=meta,
    overview=overview,
    col_types=col_types,
    missing_df=missing_df,
    outliers_df=outliers_df,
    high_corr_pairs=high_corr_pairs,
    tips=tips,
    outlier_method=outlier_method,
    corr_method=corr_method,
)

with st.sidebar:
    st.divider()
    st.header("3. Export")
    st.download_button(
        label="Download Markdown Report (.md)",
        data=report_md,
        file_name=f"{Path(filename).stem}_eda_report.md",
        mime="text/markdown",
        use_container_width=True,
    )