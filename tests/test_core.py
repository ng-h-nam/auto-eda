"""Unit tests for core Auto-EDA modules."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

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


def test_load_csv_semicolon_delimiter():
    raw = io.BytesIO(b"name;age\nAlice;20\nBob;25\n")
    df, meta = load_csv(raw)
    assert df.shape == (2, 2)
    assert meta["delimiter"] == ";"


def test_load_csv_empty_file_raises():
    with pytest.raises(DatasetLoadError):
        load_csv(io.BytesIO(b"   \n  "))


def test_load_csv_auto_parses_datetime():
    raw = io.BytesIO(b"id,created_at\n1,2026-01-10\n2,2026-02-15\n3,2026-03-20\n")
    df, meta = load_csv(raw)
    assert "created_at" in meta["parsed_dates"]
    assert pd.api.types.is_datetime64_any_dtype(df["created_at"])


def test_profiler_overview_and_classify():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "const": ["X", "X", "X", "X"],
            "age": [20, np.nan, 22, 23],
            "city": ["HCM", "HN", "DN", "HCM"],
        }
    )
    overview = get_overview(df)
    assert overview["rows"] == 4
    assert overview["columns"] == 4
    assert overview["missing_cells"] == 1

    col_types = classify_columns(df)
    assert "const" in col_types["constant"]
    assert "id" in col_types["id_like"]
    assert "age" in col_types["numeric"]
    assert "city" in col_types["categorical"]


def test_missing_report_all_nan_does_not_crash():
    df = pd.DataFrame({"empty_col": [np.nan, np.nan, np.nan]})
    report = get_missing_report(df)
    assert report.loc[0, "missing_pct"] == 100.0
    assert report.loc[0, "status"] == "Critical"


def test_detect_outliers_iqr_and_zscore():
    df = pd.DataFrame({"val": [10, 11, 12, 11, 10, 12, 11, 10, 100]})
    iqr_df = detect_outliers(df, ["val"], method="iqr")
    assert iqr_df.loc[0, "outlier_count"] == 1

    z_df = detect_outliers(df, ["val"], method="zscore")
    assert z_df.loc[0, "outlier_count"] == 0  # Small sample std pulls z-score under 3


def test_compute_correlation_detects_high_pair():
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 4, 6, 8, 10]})
    corr_matrix, pairs = compute_correlation(df, ["a", "b"], method="pearson", threshold=0.8)
    assert not corr_matrix.empty
    assert len(pairs) == 1
    assert pairs[0]["correlation"] == 1.0


def test_advisor_and_markdown_reporter():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "const": ["A"] * 6,
            "x": [10, 12, 11, 13, 12, 100],
            "y": [20, 24, 22, 26, 24, 200],
            "target": [0, 0, 0, 0, 0, 1],
        }
    )
    overview = get_overview(df)
    col_types = classify_columns(df)
    missing_df = get_missing_report(df)
    num_sum = numeric_summary(df, col_types["numeric"])
    cat_sum = categorical_summary(df, col_types["categorical"])
    outliers_df = detect_outliers(df, col_types["numeric"])
    _, pairs = compute_correlation(df, col_types["numeric"])

    tips = generate_recommendations(
        overview, col_types, missing_df, num_sum, cat_sum, outliers_df, pairs, df["target"]
    )
    assert any(t["severity"] == "Critical" and t["column"] == "const" for t in tips)

    meta = {
        "filename": "test.csv",
        "size_mb": 0.01,
        "encoding": "utf-8",
        "delimiter": ",",
    }
    md = generate_markdown_report(
        meta, overview, col_types, missing_df, outliers_df, pairs, tips
    )
    assert "# Dataset Inspection Report: `test.csv`" in md
    assert "## 5. Preprocessing Advisor" in md