"""
Stage 1 - Data prep (local).

Mirrors the Azure ML tutorial "Upload, access, and explore your data":
https://learn.microsoft.com/en-us/azure/machine-learning/tutorial-explore-data

What it does:
  1. Downloads the UCI "default of credit card clients" dataset (CSV) from the
     public Azure ML examples blob -- no authentication required.
  2. Cleans it the same way the tutorial does:
       - the raw CSV has TWO header rows, so we read with header=1
       - drops the "ID" column (an identifier, not a feature)
       - renames the label "default payment next month" -> "default"
  3. Writes a compressed Parquet file to data/cleaned-credit-card.parquet
     (Parquet compresses well and preserves schema, per the tutorial).

Run it with:   python src/prepare_data.py
"""

from pathlib import Path
import urllib.request

import pandas as pd

# Public dataset URL used throughout the Azure ML get-started tutorials.
DATA_URL = (
    "https://azuremlexamples.blob.core.windows.net/datasets/"
    "credit_card/default_of_credit_card_clients.csv"
)

# Resolve paths relative to the project root (parent of this file's folder),
# so the script works no matter what directory you run it from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "default_of_credit_card_clients.csv"
CLEANED_PARQUET = DATA_DIR / "cleaned-credit-card.parquet"

LABEL_RAW = "default payment next month"
LABEL_CLEAN = "default"


def download_raw(url: str = DATA_URL, dest: Path = RAW_CSV) -> Path:
    """Download the raw CSV to data/ if it isn't already there."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[skip] Raw CSV already present: {dest}")
        return dest
    print(f"[download] {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"[ok] Saved raw CSV -> {dest}")
    return dest


def clean(raw_csv: Path = RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV and apply the tutorial's cleaning steps."""
    # The raw file has two header rows; the real column names are on the 2nd
    # row, so we tell pandas the header is at index 1.
    df = pd.read_csv(raw_csv, header=1)

    # "ID" is a row identifier, not a predictive feature.
    if "ID" in df.columns:
        df = df.drop(columns="ID")

    # Give the label column a simple, code-friendly name.
    df = df.rename(columns={LABEL_RAW: LABEL_CLEAN})

    return df


def main() -> None:
    download_raw()
    df = clean()

    n_rows = df.shape[0]
    n_features = df.shape[1] - 1  # all columns except the label
    print(f"[info] Cleaned data shape: {n_rows} rows x {df.shape[1]} columns "
          f"({n_features} features + 1 label '{LABEL_CLEAN}')")
    print("[info] Label distribution (0 = no default, 1 = default):")
    print(df[LABEL_CLEAN].value_counts().to_string())

    CLEANED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEANED_PARQUET, index=False)
    print(f"[ok] Wrote cleaned Parquet -> {CLEANED_PARQUET}")
    print("\nNext: python src/train_local.py")


if __name__ == "__main__":
    main()
