# Auto EDA

A lightweight tool for exploratory data analysis, with a Streamlit web interface
and a command-line interface for generating reports.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
python cli.py --help
```

Core functionality, tests, and additional sample datasets can be added under
`core/`, `tests/`, and `sample_data/`.

## Sample data

- `sample_data/eda_scenarios.csv` contains 20 order records with numeric,
  categorical, boolean, date-like, constant, and unique-ID columns. Its
  `customer_age`, `promo_rate`, and `feedback_score` columns have 5%, 10%,
  and 35% missing values to demonstrate the missingness status thresholds;
  numeric values also include zero, negative adjustments, and a high outlier.
- `sample_data/duplicate_rows.csv` contains an intentionally repeated row for
  checking duplicate detection.

Run the CLI against either file, for example:

```bash
python cli.py sample_data/eda_scenarios.csv
python cli.py sample_data/duplicate_rows.csv
```
