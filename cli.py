from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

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

app = typer.Typer(help="Dataset Inspector & Auto-EDA mini (CLI)")
console = Console()

def _format_status(status: str) -> str:
    if status == "Critical":
        return "[bold red]Critical[/bold red]"
    if status == "Warning":
        return "[bold yellow]Warning[/bold yellow]"
    return "[green]OK[/green]"

def _format_severity(severity: str) -> str:
    if severity == "Critical":
        return "[bold red]Critical[/bold red]"
    if severity == "Warning":
        return "[bold yellow]Warning[/bold yellow]"
    return "[cyan]Info[/cyan]"

@app.command()
def inspect(
    csv_path: Path = typer.Argument(..., help="Path to the CSV file to inspect"),
    method: str = typer.Option(
        "iqr",
        "--method",
        "-m",
        help="Outlier detection method: iqr or zscore",
    ),
    corr: str = typer.Option(
        "pearson",
        "--corr",
        "-c",
        help="Correlation method: pearson or spearman",
    ),
    target: Optional[str] = typer.Option(
        None,
        "--target",
        "-t",
        help="Optional target column name to check class imbalance",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Optional path to save a Markdown report (e.g., report.md)",
    ),
) -> None:
    """Inspect a CSV dataset and print overview, stats, and preprocessing tips."""
    method = method.lower()
    corr = corr.lower()
    if method not in {"iqr", "zscore"}:
        console.print("[bold red]Error:[/bold red] --method must be 'iqr' or 'zscore'.")
        raise typer.Exit(code=1)
    if corr not in {"pearson", "spearman"}:
        console.print("[bold red]Error:[/bold red] --corr must be 'pearson' or 'spearman'.")
        raise typer.Exit(code=1)

    try:
        df, meta = load_csv(csv_path)
    except DatasetLoadError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if target is not None and target not in df.columns:
        console.print(f"[bold red]Error:[/bold red] Target column '{target}' not found.")
        raise typer.Exit(code=1)

    if meta.get("is_large_file"):
        console.print(
            f"[bold yellow]Warning:[/bold yellow] Large file ({meta['size_mb']} MB). "
            "Analysis may take a moment."
        )

    overview = get_overview(df)
    col_types = classify_columns(df)
    missing_df = get_missing_report(df)

    num_cols = col_types["numeric"]
    cat_cols = col_types["categorical"]

    num_sum = numeric_summary(df, num_cols)
    cat_sum = categorical_summary(df, cat_cols)
    outliers_df = detect_outliers(df, num_cols, method=method)
    _, high_corr_pairs = compute_correlation(df, num_cols, method=corr, threshold=0.8)

    target_series = df[target] if target else None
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

    # 1. Overview panel
    summary = (
        f"[bold]File:[/bold] {meta['filename']} "
        f"({meta['size_mb']} MB | encoding: {meta['encoding']} | delimiter: {repr(meta['delimiter'])})\n"
        f"[bold]Shape:[/bold] {overview['rows']} rows x {overview['columns']} columns "
        f"(RAM: {overview['memory_mb']} MB)\n"
        f"[bold]Missing total:[/bold] {overview['missing_cells']} cells ({overview['missing_pct']}%)\n"
        f"[bold]Duplicates:[/bold] {overview['duplicate_rows']} rows ({overview['duplicate_pct']}%)\n"
        f"[bold]Column types:[/bold] "
        f"Numeric={len(num_cols)}, "
        f"Categorical={len(cat_cols)}, "
        f"Datetime={len(col_types['datetime'])}, "
        f"Constant={len(col_types['constant'])}, "
        f"ID-like={len(col_types['id_like'])}"
    )
    console.print(Panel(summary, title="Dataset Overview", expand=False))

    # 2. Schema & Missing table
    missing_table = Table(title="Schema & Missing Report")
    missing_table.add_column("Column", style="cyan", no_wrap=True)
    missing_table.add_column("Dtype")
    missing_table.add_column("Unique", justify="right")
    missing_table.add_column("Missing", justify="right")
    missing_table.add_column("Missing %", justify="right")
    missing_table.add_column("Status", justify="center")

    for _, row in missing_df.iterrows():
        missing_table.add_row(
            str(row["column"]),
            str(row["dtype"]),
            str(row["nunique"]),
            str(row["missing_count"]),
            f"{row['missing_pct']:.2f}%",
            _format_status(str(row["status"])),
        )
    console.print(missing_table)

    # 3. Outliers table
    if not outliers_df.empty:
        outlier_table = Table(title=f"Outliers Report ({method.upper()})")
        outlier_table.add_column("Column", style="cyan", no_wrap=True)
        outlier_table.add_column("Lower Bound", justify="right")
        outlier_table.add_column("Upper Bound", justify="right")
        outlier_table.add_column("Count", justify="right")
        outlier_table.add_column("Outlier %", justify="right")

        for _, row in outliers_df.iterrows():
            outlier_table.add_row(
                str(row["column"]),
                f"{row['lower_bound']:.4f}",
                f"{row['upper_bound']:.4f}",
                str(int(row["outlier_count"])),
                f"{row['outlier_pct']:.2f}%",
            )
        console.print(outlier_table)
    else:
        console.print("[dim]No numeric columns available for outlier detection.[/dim]")

    # 4. High Correlations table
    if high_corr_pairs:
        corr_table = Table(title=f"High Correlations ({corr.capitalize()}, |r| >= 0.8)")
        corr_table.add_column("Feature 1", style="cyan")
        corr_table.add_column("Feature 2", style="cyan")
        corr_table.add_column("Correlation", justify="right")

        for pair in high_corr_pairs:
            corr_table.add_row(
                pair["feature_1"],
                pair["feature_2"],
                f"{pair['correlation']:.4f}",
            )
        console.print(corr_table)
    else:
        console.print(
            f"[dim]No strongly correlated pairs (|r| >= 0.8) found using {corr}.[/dim]"
        )

    # 5. Preprocessing Advisor table
    if tips:
        advisor_table = Table(title="Preprocessing Advisor")
        advisor_table.add_column("Severity", justify="center", no_wrap=True)
        advisor_table.add_column("Column", style="cyan")
        advisor_table.add_column("Issue")
        advisor_table.add_column("Suggestion")

        for tip in tips:
            advisor_table.add_row(
                _format_severity(tip["severity"]),
                tip["column"],
                tip["issue"],
                tip["suggestion"],
            )
        console.print(advisor_table)
    else:
        console.print("[green]No major preprocessing issues detected![/green]")

    if output is not None:
        report_md = generate_markdown_report(
            meta=meta,
            overview=overview,
            col_types=col_types,
            missing_df=missing_df,
            outliers_df=outliers_df,
            high_corr_pairs=high_corr_pairs,
            tips=tips,
            outlier_method=method,
            corr_method=corr,
        )
        output.write_text(report_md, encoding="utf-8")
        console.print(f"[bold green]Saved Markdown report to:[/bold green] {output}")

if __name__ == "__main__":
    app()