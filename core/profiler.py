"""Dataset profiling utilities."""
from __future__ import annotations

import pandas as pd

def get_overview(df: pd.DataFrame) -> dict:
    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols

    missing_cells = int(df.isna().sum().sum())
    missing_pct = round(missing_cells / total_cells, 2) if total_cells else 0.0

    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = round((duplicate_rows / n_rows) * 100, 2) if n_rows > 0 else 0.0

    memory_mb = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 4)

    return {
        "rows": n_rows,
        "columns": n_cols,
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": duplicate_pct,
        "memory_mb": memory_mb,
    }

def classify_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {
        "numeric": [],
        "categorical": [],
        "datetime": [],
        "constant": [],
        "id_like": [],
    }

    n_rows = len(df)

    for col in df.columns:
        series = df[col]
        nunique = series.nunique(dropna=True)

        if nunique <= 1:
            result["constant"].append(col)
            continue

        if pd.api.types.is_datetime64_any_dtype(series):
            result["datetime"].append(col)
        elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            result["numeric"].append(col)
        else:
            result["categorical"].append(col)

        if n_rows > 0 and nunique == n_rows and (
            pd.api.types.is_integer_dtype(series)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            result["id_like"].append(col)

    return result

def get_missing_report(df: pd.DataFrame) -> pd.DataFrame:
    n_rows = len(df)
    rows = []

    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        missing_pct = round((missing_count / n_rows) * 100, 2) if n_rows > 0 else 0.0

        if missing_pct > 30:
            status = "Critical"
        elif missing_pct > 5:
            status = "Warning"
        else:
            status = "OK"

        rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "nunique": int(df[col].nunique(dropna=True)),
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "status": status,
            }
        )

    report_df = pd.DataFrame(rows)
    if not report_df.empty:
        report_df = report_df.sort_values(by="missing_pct", ascending=False).reset_index(drop=True)
    return report_df