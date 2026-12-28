"""Command-line entry point for dataset reports."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from core.loader import DatasetLoadError, load_csv
from core.profiler import classify_columns, get_missing_report, get_overview

app = typer.Typer(help="Dataset Inspector & Auto-EDA mini (CLI)")
console = Console()

def _format_status(status: str) -> str:
    if status == "Critical":
        return "[bold red]Critical[/bold red]"
    if status == "Warning":
        return "[bold yellow]Warning[/bold yellow]"
    return "[green]OK[/green]"

@app.command()
def inspect(
    csv_path: Path = typer.Argument(..., help="Path to the CSV file to analyze"),
) -> None:
    """Read a CSV file and print a summary and missing-value report."""
    try:
        df, meta = load_csv(csv_path)
    except DatasetLoadError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if meta.get("is_large_file"):
        console.print(
            f"[bold yellow]Warning:[/bold yellow] The file is large ({meta['size_mb']} MB); "
            "analysis may take longer."
        )

    overview = get_overview(df)
    col_types = classify_columns(df)
    missing_df = get_missing_report(df)

    summary = (
        f"[bold]File:[/bold] {meta['filename']} "
        f"({meta['size_mb']} MB | encoding: {meta['encoding']} | delimiter: {repr(meta['delimiter'])})\n"
        f"[bold]Shape:[/bold] {overview['rows']} rows x {overview['columns']} columns "
        f"(RAM: {overview['memory_mb']} MB)\n"
        f"[bold]Missing total:[/bold] {overview['missing_cells']} cells ({overview['missing_pct']}%)\n"
        f"[bold]Duplicate rows:[/bold] {overview['duplicate_rows']} ({overview['duplicate_pct']}%)\n"
        f"[bold]Column types:[/bold] "
        f"Numeric={len(col_types['numeric'])}, "
        f"Categorical={len(col_types['categorical'])}, "
        f"Datetime={len(col_types['datetime'])}, "
        f"Constant={len(col_types['constant'])}, "
        f"ID-like={len(col_types['id_like'])}"
    )
    console.print(Panel(summary, title="Dataset Overview", expand=False))

    table = Table(title="Schema & Missing Report")
    table.add_column("Column", style="cyan", no_wrap=True)
    table.add_column("Dtype")
    table.add_column("Unique", justify="right")
    table.add_column("Missing", justify="right")
    table.add_column("Missing %", justify="right")
    table.add_column("Status", justify="center")

    for _, row in missing_df.iterrows():
        table.add_row(
            str(row["column"]),
            str(row["dtype"]),
            str(row["nunique"]),
            str(row["missing_count"]),
            f"{row['missing_pct']:.2f}%",
            _format_status(str(row["status"])),
        )

    console.print(table)

if __name__ == "__main__":
    app()