"""Statistical analysis utilities: distributions, outliers, and correlations."""
from __future__ import annotations

import numpy as np
import pandas as pd


def numeric_summary(df: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
    """Compute descriptive statistics and skewness flags for numeric columns."""
    rows: list[dict] = []

    for col in num_cols:
        series = df[col].dropna()
        if series.empty:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        # Need at least 3 values for meaningful skewness, 4 for kurtosis
        skew_val = float(series.skew()) if len(series) >= 3 else 0.0
        kurt_val = float(series.kurt()) if len(series) >= 4 else 0.0

        rows.append(
            {
                "column": col,
                "count": int(series.count()),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "std": round(float(series.std()), 4) if len(series) >= 2 else 0.0,
                "min": round(float(series.min()), 4),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "max": round(float(series.max()), 4),
                "skewness": round(skew_val, 4),
                "kurtosis": round(kurt_val, 4),
                "is_skewed": abs(skew_val) > 1.0,
            }
        )

    return pd.DataFrame(rows)

def categorical_summary(
    df: pd.DataFrame,
    cat_cols: list[str],
    top_n: int = 10,
) -> dict[str, dict]:
    """Compute cardinality, mode, and top-N value counts for categorical columns."""
    summary: dict[str, dict] = {}
    n_rows = len(df)

    for col in cat_cols:
        series = df[col].dropna()
        if series.empty:
            continue

        value_counts = series.value_counts()
        cardinality = int(value_counts.shape[0])
        mode_value = str(value_counts.index[0])
        mode_count = int(value_counts.iloc[0])
        mode_pct = round((mode_count / len(series)) * 100, 2)

        top_df = value_counts.head(top_n).reset_index()
        top_df.columns = ["value", "count"]
        top_df["pct"] = (top_df["count"] / len(series) * 100).round(2)

        # High cardinality heuristic for advisor.py later
        high_cardinality = cardinality > 20 and (
            n_rows > 0 and (cardinality / n_rows) > 0.3
        )

        summary[col] = {
            "cardinality": cardinality,
            "mode": mode_value,
            "mode_count": mode_count,
            "mode_pct": mode_pct,
            "high_cardinality": high_cardinality,
            "top_values": top_df,
        }

    return summary

def detect_outliers(
    df: pd.DataFrame,
    num_cols: list[str],
    method: str = "iqr",
) -> pd.DataFrame:
    """Detect outliers in numeric columns using 'iqr' or 'zscore'."""
    method = method.lower()
    if method not in {"iqr", "zscore"}:
        raise ValueError("method must be 'iqr' or 'zscore'.")

    rows: list[dict] = []

    for col in num_cols:
        series = df[col].dropna()
        if series.empty:
            continue

        if method == "iqr":
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            mask = (series < lower) | (series > upper)
        else:
            std = float(series.std(ddof=0))
            if std == 0 or np.isnan(std):
                lower, upper = float(series.min()), float(series.max())
                mask = pd.Series(False, index=series.index)
            else:
                mean = float(series.mean())
                z_scores = (series - mean) / std
                lower = mean - 3.0 * std
                upper = mean + 3.0 * std
                mask = z_scores.abs() > 3.0

        outlier_count = int(mask.sum())
        outlier_pct = round((outlier_count / len(series)) * 100, 2)

        rows.append(
            {
                "column": col,
                "method": method,
                "lower_bound": round(lower, 4),
                "upper_bound": round(upper, 4),
                "outlier_count": outlier_count,
                "outlier_pct": outlier_pct,
            }
        )

    result_df = pd.DataFrame(rows)
    if not result_df.empty:
        result_df = result_df.sort_values(
            by="outlier_pct", ascending=False
        ).reset_index(drop=True)
    return result_df

def compute_correlation(
    df: pd.DataFrame,
    num_cols: list[str],
    method: str = "pearson",
    threshold: float = 0.8,
) -> tuple[pd.DataFrame, list[dict]]:
    """Compute correlation matrix and extract strongly correlated pairs."""
    method = method.lower()
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'.")

    if len(num_cols) < 2:
        return pd.DataFrame(), []

    corr_matrix = df[num_cols].corr(method=method)
    high_pairs: list[dict] = []

    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_matrix.iloc[i, j]
            if pd.isna(val):
                continue
            if abs(val) >= threshold:
                high_pairs.append(
                    {
                        "feature_1": cols[i],
                        "feature_2": cols[j],
                        "correlation": round(float(val), 4),
                    }
                )

    high_pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return corr_matrix, high_pairs