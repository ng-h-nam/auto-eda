"""Rule-based preprocessing recommendations from profiling and stats outputs."""
from __future__ import annotations

import pandas as pd

SEVERITY_ORDER = {"Critical": 0, "Warning": 1, "Info": 2}


def _make_tip(severity: str, column: str, issue: str, suggestion: str) -> dict:
    return {
        "severity": severity,
        "column": column,
        "issue": issue,
        "suggestion": suggestion,
    }

def _check_dataset_and_roles(overview: dict, col_types: dict[str, list[str]]) -> list[dict]:
    tips: list[dict] = []

    dup_rows = overview.get("duplicate_rows", 0)
    dup_pct = overview.get("duplicate_pct", 0.0)
    if dup_rows > 0:
        severity = "Warning" if dup_pct >= 1.0 else "Info"
        tips.append(
            _make_tip(
                severity,
                "__dataset__",
                f"{dup_rows} duplicate rows ({dup_pct}%)",
                "Verify whether duplicates are valid repeated records; otherwise drop them with df.drop_duplicates().",
            )
        )

    for col in col_types.get("constant", []):
        tips.append(
            _make_tip(
                "Critical",
                col,
                "Constant or all-missing column (nunique <= 1)",
                "Drop this column before training because it carries zero predictive variance.",
            )
        )

    for col in col_types.get("id_like", []):
        tips.append(
            _make_tip(
                "Warning",
                col,
                "Unique identifier-like column (nunique == row count)",
                "Exclude from model features to avoid overfitting and potential data leakage.",
            )
        )

    return tips

def _check_missing_and_distributions(
    missing_df: pd.DataFrame,
    col_types: dict[str, list[str]],
    num_summary: pd.DataFrame,
    cat_summary: dict[str, dict],
) -> list[dict]:
    tips: list[dict] = []

    # Map skewed numeric columns for smarter imputation advice
    skewed_cols: set[str] = set()
    if not num_summary.empty:
        skewed_cols = set(num_summary.loc[num_summary["is_skewed"], "column"])

    num_cols = set(col_types.get("numeric", []))
    cat_cols = set(col_types.get("categorical", []))

    # 1. Missing values
    for _, row in missing_df.iterrows():
        col = str(row["column"])
        pct = float(row["missing_pct"])
        if pct <= 5.0:
            continue

        if pct > 30.0:
            tips.append(
                _make_tip(
                    "Critical",
                    col,
                    f"High missing rate ({pct:.2f}%)",
                    "Consider dropping the column or adding a missingness indicator before imputing.",
                )
            )
        elif col in num_cols:
            strategy = "median" if col in skewed_cols else "mean"
            tips.append(
                _make_tip(
                    "Warning",
                    col,
                    f"Moderate missing rate ({pct:.2f}%)",
                    f"Impute missing numeric values with the {strategy}.",
                )
            )
        elif col in cat_cols:
            tips.append(
                _make_tip(
                    "Warning",
                    col,
                    f"Moderate missing rate ({pct:.2f}%)",
                    "Impute missing categorical values with the mode or an explicit 'Unknown' category.",
                )
            )

    # 2. Skewed numeric columns
    if not num_summary.empty:
        for _, row in num_summary.iterrows():
            if bool(row["is_skewed"]):
                col = str(row["column"])
                skew = float(row["skewness"])
                tips.append(
                    _make_tip(
                        "Info",
                        col,
                        f"Strong skewness ({skew:.2f})",
                        "Consider a log1p (for non-negative values) or Yeo-Johnson transformation.",
                    )
                )

    # 3. High cardinality categorical columns
    for col, info in cat_summary.items():
        if info.get("high_cardinality"):
            card = info["cardinality"]
            tips.append(
                _make_tip(
                    "Warning",
                    col,
                    f"High cardinality ({card} unique categories)",
                    "Prefer Frequency or Target Encoding instead of One-Hot Encoding to avoid feature explosion.",
                )
            )

    return tips

def _check_outliers_and_correlations(
    outliers_df: pd.DataFrame,
    high_corr_pairs: list[dict],
) -> list[dict]:
    tips: list[dict] = []

    if not outliers_df.empty:
        for _, row in outliers_df.iterrows():
            pct = float(row["outlier_pct"])
            if pct <= 0:
                continue
            col = str(row["column"])
            method = str(row["method"]).upper()
            severity = "Warning" if pct >= 5.0 else "Info"
            tips.append(
                _make_tip(
                    severity,
                    col,
                    f"{int(row['outlier_count'])} outliers detected ({pct:.2f}% via {method})",
                    "Inspect whether outliers are data errors; consider clipping, RobustScaler, or tree-based models.",
                )
            )

    for pair in high_corr_pairs:
        f1, f2, corr = pair["feature_1"], pair["feature_2"], pair["correlation"]
        tips.append(
            _make_tip(
                "Warning",
                f"{f1}, {f2}",
                f"High correlation ({corr:.2f})",
                "Potential multicollinearity. Consider dropping one feature or applying PCA for linear models.",
            )
        )

    return tips


def generate_recommendations(
    overview: dict,
    col_types: dict[str, list[str]],
    missing_df: pd.DataFrame,
    num_summary: pd.DataFrame,
    cat_summary: dict[str, dict],
    outliers_df: pd.DataFrame,
    high_corr_pairs: list[dict],
    target_series: pd.Series | None = None,
) -> list[dict]:
    """Combine all profiling and statistical signals into prioritized preprocessing tips."""
    tips: list[dict] = []
    tips.extend(_check_dataset_and_roles(overview, col_types))
    tips.extend(_check_missing_and_distributions(missing_df, col_types, num_summary, cat_summary))
    tips.extend(_check_outliers_and_correlations(outliers_df, high_corr_pairs))

    # Optional target imbalance check (classification)
    if target_series is not None:
        non_null = target_series.dropna()
        if not non_null.empty and non_null.nunique() <= 20:
            top_pct = float(non_null.value_counts(normalize=True).iloc[0] * 100)
            if top_pct >= 75.0:
                tips.append(
                    _make_tip(
                        "Warning",
                        str(target_series.name),
                        f"Class imbalance detected (majority class: {top_pct:.2f}%)",
                        "Use stratified splitting, class weights, or F1/ROC-AUC instead of plain accuracy.",
                    )
                )

    tips.sort(key=lambda item: SEVERITY_ORDER.get(item["severity"], 99))
    return tips

