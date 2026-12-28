"""Markdown report exporter shared by both CLI and Streamlit Web UI."""
from __future__ import annotations

from datetime import datetime

import pandas as pd


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a Markdown table without external dependencies."""
    if df.empty:
        return "_No data available._"

    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]

    for _, row in df.iterrows():
        values = [str(row[col]).replace("\n", " ") for col in df.columns]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def generate_markdown_report(
    meta: dict,
    overview: dict,
    col_types: dict[str, list[str]],
    missing_df: pd.DataFrame,
    outliers_df: pd.DataFrame,
    high_corr_pairs: list[dict],
    tips: list[dict],
    outlier_method: str = "iqr",
    corr_method: str = "pearson",
) -> str:
    """Build a complete EDA summary report in Markdown format."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    sections: list[str] = [
        f"# Dataset Inspection Report: `{meta['filename']}`",
        f"_Generated on {timestamp}_",
        "",
        "## 1. Overview",
        f"- **File size:** {meta['size_mb']} MB (encoding: `{meta['encoding']}`, delimiter: `{repr(meta['delimiter'])}`)",
        f"- **Shape:** {overview['rows']} rows × {overview['columns']} columns (RAM: {overview['memory_mb']} MB)",
        f"- **Missing cells:** {overview['missing_cells']} ({overview['missing_pct']}%)",
        f"- **Duplicate rows:** {overview['duplicate_rows']} ({overview['duplicate_pct']}%)",
        "",
        "### Column Roles",
        f"- **Numeric ({len(col_types['numeric'])}):** {', '.join(col_types['numeric']) or '-'}",
        f"- **Categorical ({len(col_types['categorical'])}):** {', '.join(col_types['categorical']) or '-'}",
        f"- **Datetime ({len(col_types['datetime'])}):** {', '.join(col_types['datetime']) or '-'}",
        f"- **Constant ({len(col_types['constant'])}):** {', '.join(col_types['constant']) or '-'}",
        f"- **ID-like ({len(col_types['id_like'])}):** {', '.join(col_types['id_like']) or '-'}",
        "",
        "## 2. Schema & Missing Report",
        _df_to_markdown(missing_df),
        "",
        f"## 3. Outliers Report ({outlier_method.upper()})",
        _df_to_markdown(outliers_df),
        "",
        f"## 4. High Correlations ({corr_method.capitalize()}, |r| >= 0.8)",
    ]

    if high_corr_pairs:
        corr_df = pd.DataFrame(high_corr_pairs)
        sections.append(_df_to_markdown(corr_df))
    else:
        sections.append(f"_No strongly correlated pairs (|r| >= 0.8) found using {corr_method}._")

    sections.extend(["", "## 5. Preprocessing Advisor"])
    if tips:
        for tip in tips:
            sections.append(
                f"- **[{tip['severity']}] `{tip['column']}`** — {tip['issue']}. "
                f"*Suggestion:* {tip['suggestion']}"
            )
    else:
        sections.append("_No major preprocessing issues detected._")

    return "\n".join(sections) + "\n"