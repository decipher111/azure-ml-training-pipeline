"""
Azure ML Stage 3a - Register the dataset as a versioned data asset.

Mirrors the data-asset portion of tutorial-explore-data / tutorial-train-model.
Creates (or reuses) a data asset named "credit-card" pointing at the public
dataset URL. A data asset is a friendly, versioned bookmark to data in the cloud.

Prerequisites:
  - config/azure_config.json filled in (or AZ_* env vars), and `az login`.

Run it with:   python azureml/create_data_asset.py
"""

from _client import get_ml_client

DATA_URL = (
    "https://azuremlexamples.blob.core.windows.net/datasets/"
    "credit_card/default_of_credit_card_clients.csv"
)
ASSET_NAME = "credit-card"
ASSET_VERSION = "initial"


def main() -> None:
    ml_client = get_ml_client()
    if ml_client is None:
        return  # No workspace configured -- safe no-op.

    from azure.ai.ml.constants import AssetTypes
    from azure.ai.ml.entities import Data

    my_data = Data(
        name=ASSET_NAME,
        version=ASSET_VERSION,
        description="Credit card default dataset (UCI).",
        path=DATA_URL,
        type=AssetTypes.URI_FILE,
    )

    # Create the asset only if this version doesn't already exist.
    try:
        existing = ml_client.data.get(name=ASSET_NAME, version=ASSET_VERSION)
        print(f"[ok] Data asset already exists: {existing.name} v{existing.version}")
    except Exception:
        created = ml_client.data.create_or_update(my_data)
        print(f"[ok] Data asset created: {created.name} v{created.version}")
        print(f"     URI: {created.path}")


if __name__ == "__main__":
    main()
