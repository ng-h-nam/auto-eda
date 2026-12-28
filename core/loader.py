"""CSV loading utilities."""
from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

import pandas as pd

ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")
DELIMITERS = (",", ";", "\t")

FileSource = Union[str, Path, BinaryIO]


class DatasetLoadError(ValueError):
    """Raised when a CSV file cannot be read."""


def _read_raw_bytes(file_source: FileSource) -> tuple[bytes, str, float]:
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise DatasetLoadError(f"File not found: {path}")
        if not path.is_file():
            raise DatasetLoadError(f"Path is not a file: {path}")
        raw = path.read_bytes()
        name = path.name
    else:
        file_source.seek(0)
        raw = file_source.read()
        name = getattr(file_source, "name", "uploaded.csv")

    if not raw or not raw.strip():
        raise DatasetLoadError("The CSV file is empty or contains only whitespace.")

    size_mb = round(len(raw) / (1024 * 1024), 4)
    return raw, name, size_mb


def _detect_delimiter(sample_text: str) -> str:
    lines = sample_text.splitlines()
    first_line = lines[0] if lines else ""

    counts = {delim: first_line.count(delim) for delim in DELIMITERS}
    best_delim = max(counts, key=counts.get)
    return best_delim if counts[best_delim] > 0 else ","


def load_csv(file_source: FileSource) -> tuple[pd.DataFrame, dict]:
    raw, name, size_mb = _read_raw_bytes(file_source)
    last_error: Exception | None = None

    for encoding in ENCODINGS:
        try:
            text_sample = raw[:4096].decode(encoding)
            delimiter = _detect_delimiter(text_sample)
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=delimiter)

            if len(df.columns) == 0:
                raise DatasetLoadError("The CSV file contains no data columns.")

            metadata = {
                "filename": name,
                "size_mb": size_mb,
                "is_large_file": size_mb > 50,
                "encoding": encoding,
                "delimiter": delimiter,
                "is_empty_rows": df.empty,
            }
            return df, metadata

        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise DatasetLoadError("The CSV file contains no data.") from exc

    raise DatasetLoadError(
        f"Could not read '{name}' using encodings {ENCODINGS}. Last error: {last_error}"
    )