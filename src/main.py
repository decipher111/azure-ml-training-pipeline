"""
Stage 3 - Training script for the Azure ML command job.

Mirrors the Azure ML tutorial "Train a model":
https://learn.microsoft.com/en-us/azure/machine-learning/tutorial-train-model

This is the script that the cloud COMMAND JOB runs (see azureml/submit_job.py).
It is intentionally self-contained and runnable BOTH locally and in Azure ML:

  Local (proves the script is correct before any cloud submit):
    python src/main.py --data data/cleaned-credit-card.parquet \
        --registered_model_name credit_defaults_model

  Local against the raw URL (exactly what the cloud job passes by default):
    python src/main.py \
        --data https://azuremlexamples.blob.core.windows.net/datasets/credit_card/default_of_credit_card_clients.csv \
        --registered_model_name credit_defaults_model

When run inside Azure ML, MLflow tracking is wired to the workspace
automatically and `registered_model_name` registers the model in the
workspace model registry.
"""

import argparse
import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# The dataset's label is named differently in the raw CSV vs. our cleaned Parquet.
RAW_LABEL = "default payment next month"
CLEAN_LABEL = "default"


def load_dataframe(path: str) -> pd.DataFrame:
    """Load either the raw CSV (two headers + ID col) or the cleaned Parquet."""
    if str(path).lower().endswith(".parquet"):
        # Cleaned Parquet from Stage 1: already has no ID col and label="default".
        return pd.read_parquet(path)
    # Raw CSV path (local file or https URL): second row holds the headers,
    # first column is the ID, which index_col=0 discards.
    return pd.read_csv(path, header=1, index_col=0)


def resolve_label(df: pd.DataFrame) -> str:
    """Return whichever label column name is present, and normalize to it."""
    if CLEAN_LABEL in df.columns:
        return CLEAN_LABEL
    if RAW_LABEL in df.columns:
        return RAW_LABEL
    raise KeyError(
        f"Could not find a label column ('{CLEAN_LABEL}' or '{RAW_LABEL}') "
        f"in the data. Columns seen: {list(df.columns)[:5]}..."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="path or URL to input data")
    parser.add_argument("--test_train_ratio", type=float, required=False, default=0.25)
    parser.add_argument("--n_estimators", required=False, default=100, type=int)
    parser.add_argument("--learning_rate", required=False, default=0.1, type=float)
    parser.add_argument("--registered_model_name", type=str, required=True, help="model name")
    args = parser.parse_args()

    # Start an MLflow run. Inside Azure ML this is tracked to the workspace;
    # locally it writes to ./mlruns.
    mlflow.start_run()
    mlflow.sklearn.autolog()

    # ---------------- prepare the data ----------------
    print(" ".join(f"{k}={v}" for k, v in vars(args).items()))
    print("input data:", args.data)

    credit_df = load_dataframe(args.data)
    label = resolve_label(credit_df)

    mlflow.log_metric("num_samples", credit_df.shape[0])
    mlflow.log_metric("num_features", credit_df.shape[1] - 1)

    train_df, test_df = train_test_split(credit_df, test_size=args.test_train_ratio)

    # ---------------- train the model ----------------
    y_train = train_df.pop(label)
    X_train = train_df.values
    y_test = test_df.pop(label)
    X_test = test_df.values

    print(f"Training with data of shape {X_train.shape}")
    clf = GradientBoostingClassifier(
        n_estimators=args.n_estimators, learning_rate=args.learning_rate
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))

    # ---------------- save and register the model ----------------
    print("Registering the model via MLflow")
    mlflow.sklearn.log_model(
        sk_model=clf,
        registered_model_name=args.registered_model_name,
        artifact_path=args.registered_model_name,
    )
    mlflow.sklearn.save_model(
        sk_model=clf,
        path=os.path.join(args.registered_model_name, "trained_model"),
    )

    mlflow.end_run()


if __name__ == "__main__":
    main()
