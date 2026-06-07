"""
Stage 2 - Local model development (local).

Mirrors the Azure ML tutorial "Model development on a cloud workstation":
https://learn.microsoft.com/en-us/azure/machine-learning/tutorial-cloud-workstation

What it does:
  - Loads the cleaned Parquet from Stage 1 (falls back to downloading the raw
    dataset if you haven't run prepare_data.py yet).
  - Splits into train/test, then trains TWO models so you can compare them:
        1. GradientBoostingClassifier(n_estimators=100, learning_rate=0.1)
        2. AdaBoostClassifier()
  - Uses MLflow autologging to record params, metrics, and the model for each
    run into a LOCAL ./mlruns store -- this reproduces the tutorial's
    "examine the results" step without needing the Azure ML studio.

Run it with:        python src/train_local.py
Compare the runs:   mlflow ui   (then open http://127.0.0.1:5000)
"""

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_PARQUET = PROJECT_ROOT / "data" / "cleaned-credit-card.parquet"
RAW_URL = (
    "https://azuremlexamples.blob.core.windows.net/datasets/"
    "credit_card/default_of_credit_card_clients.csv"
)
LABEL = "default"
EXPERIMENT = "Develop on cloud tutorial"


def load_data() -> pd.DataFrame:
    """Prefer the cleaned Parquet from Stage 1; otherwise read the raw URL."""
    if CLEANED_PARQUET.exists():
        print(f"[data] Loading cleaned Parquet: {CLEANED_PARQUET}")
        return pd.read_parquet(CLEANED_PARQUET)

    print("[data] Cleaned Parquet not found -- reading raw dataset from the web.")
    print("       (Tip: run `python src/prepare_data.py` first for the full flow.)")
    df = pd.read_csv(RAW_URL, header=1, index_col=0)  # index_col drops "ID"
    return df.rename(columns={"default payment next month": LABEL})


def split(df: pd.DataFrame):
    train_df, test_df = train_test_split(df, test_size=0.25, random_state=42)
    y_train = train_df.pop(LABEL)
    X_train = train_df.values
    y_test = test_df.pop(LABEL)
    X_test = test_df.values
    return X_train, X_test, y_train, y_test


def train_one(name: str, model, X_train, X_test, y_train, y_test) -> None:
    """Train + evaluate a single model inside its own MLflow run."""
    print(f"\n===== {name} =====")
    print(f"Training with data of shape {X_train.shape}")
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        print(classification_report(y_test, y_pred))


def main() -> None:
    # Local MLflow tracking store (a ./mlruns folder is created automatically).
    mlflow.set_experiment(EXPERIMENT)
    # Autologging captures params, metrics, and the fitted model for each run.
    mlflow.sklearn.autolog()

    df = load_data()
    X_train, X_test, y_train, y_test = split(df)

    train_one(
        "GradientBoosting",
        GradientBoostingClassifier(n_estimators=100, learning_rate=0.1),
        X_train, X_test, y_train, y_test,
    )
    train_one(
        "AdaBoost",
        AdaBoostClassifier(),
        X_train, X_test, y_train, y_test,
    )

    print("\n[ok] Two runs logged to the local ./mlruns store.")
    print("     Compare them with:  mlflow ui   -> http://127.0.0.1:5000")
    print("\nNext (prove the cloud job script works locally):")
    print("  python src/main.py --data data/cleaned-credit-card.parquet "
          "--registered_model_name credit_defaults_model")


if __name__ == "__main__":
    main()
