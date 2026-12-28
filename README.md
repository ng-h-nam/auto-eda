# Dataset Inspector & Auto-EDA Mini

A lightweight exploratory data analysis toolkit for profiling CSV datasets and identifying preprocessing opportunities.  
Available as both an interactive Streamlit web app and a Typer/Rich command-line tool.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](YOUR_STREAMLIT_CLOUD_URL)

<!-- Replace YOUR_STREAMLIT_CLOUD_URL with the deployed Streamlit Cloud URL. -->

## Key Features

### Data Profiling
- CSV loading with UTF-8, UTF-8-SIG, and Latin-1 encoding detection.
- Automatic delimiter detection for comma-, semicolon-, and tab-separated CSV files.
- Automatic datetime parsing for suitable text columns.
- Dataset overview: shape, memory usage, missing cells, and duplicate rows.
- Schema and role classification for numeric, categorical, datetime, constant, and ID-like columns.
- Missing-value counts, percentages, and severity status.

### Stats & Outlier Detection
- Numeric summaries with count, mean, median, standard deviation, quartiles, min/max, skewness, and kurtosis.
- Categorical summaries with cardinality, mode, and top value counts.
- IQR and Z-score outlier detection.
- Pearson and Spearman correlation matrices.
- Strong-correlation pair detection with an absolute correlation threshold of `0.8`.

### Preprocessing Advisor
- Rule-based recommendations for duplicate rows, constant columns, ID-like columns, and missing values.
- Numeric imputation guidance based on skewness.
- Skew, high-cardinality, outlier, multicollinearity, and target-class-imbalance advice.
- Recommendations prioritized by Critical, Warning, and Info severity.

### Interactive Web UI
- Upload a CSV or load the bundled Titanic sample dataset.
- Choose IQR/Z-score outlier detection and Pearson/Spearman correlation.
- Inspect overview metrics, missing values, distributions, correlations, and advisor results in separate tabs.
- Select an optional target column to preview class balance or distribution.
- Download the analysis as a Markdown report.
- Interactive Plotly charts, with large dataset plots sampled to 10,000 rows.

### CLI
- Rich, terminal-friendly tables and panels for dataset summaries.
- Configurable outlier and correlation methods.
- Optional target-column analysis.
- Optional Markdown report output.

### Markdown Report Export
- Shared report generator for the CLI and Streamlit app.
- Includes overview, column roles, missing-value schema, outliers, strong correlations, and preprocessing recommendations.

## Tech Stack

- **Python 3.10+ (tested on 3.12)**
- **Pandas** and **NumPy** for data processing and statistics
- **SciPy** for statistical support
- **Streamlit** for the web interface
- **Plotly** for interactive visualizations
- **Typer** and **Rich** for the command-line interface
- **Pytest** for unit testing

## Project Structure

```text
auto-eda/
├── app.py                  # Streamlit web application
├── cli.py                  # Typer command-line application
├── requirements.txt        # Python dependencies
├── core/
│   ├── __init__.py
│   ├── advisor.py          # Preprocessing recommendation rules
│   ├── loader.py           # CSV loading, encoding, and datetime parsing
│   ├── profiler.py         # Dataset overview and column classification
│   ├── reporter.py         # Markdown report generation
│   └── stats.py            # Numeric, categorical, outlier, and correlation statistics
├── sample_data/
│   ├── duplicate_rows.csv
│   ├── eda_scenarios.csv
│   ├── housing.csv
│   └── titanic.csv
└── tests/
    └── test_core.py        # Core module tests
```

## Quick Start

Clone the repository and enter the project directory:

```bash
git clone https://github.com/ng-h-nam/auto-eda.git
cd auto-eda
```

### Option 1: Conda

```bash
conda create -n auto-eda python=3.12 -y
conda activate auto-eda
python -m pip install -r requirements.txt
```

### Option 2: Python venv

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Usage

### Streamlit App

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal. Upload a CSV file or load the bundled Titanic dataset, adjust the analysis settings, and download a Markdown report from the sidebar.

### CLI

Run the default IQR and Pearson analysis:

```bash
python cli.py sample_data/titanic.csv
```

Use Z-score outliers, Spearman correlation, a target column, and Markdown export:

```bash
python cli.py sample_data/titanic.csv --method zscore --corr spearman --target Survived --output titanic_eda_report.md
```

CLI options:

| Option | Values | Description |
|---|---|---|
| `--method`, `-m` | `iqr`, `zscore` | Outlier detection method |
| `--corr`, `-c` | `pearson`, `spearman` | Correlation method |
| `--target`, `-t` | Column name | Optional target-column balance analysis |
| `--output`, `-o` | File path | Save the complete Markdown report |

## Running Tests

```bash
python -m pytest -v
```

## Roadmap

- Train-test drift detection with distribution comparisons and drift summaries.
- Generate ready-to-run scikit-learn preprocessing Pipeline code.
- Add configurable missing-value and outlier thresholds.
- Add support for additional tabular formats.
