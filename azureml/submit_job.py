"""
Azure ML Stage 3c - Submit the command job that trains + registers the model.

Mirrors the "Configure the command" + "Submit the job" steps of
tutorial-train-model. Submits a command job that runs src/main.py on serverless
compute, inside the "aml-scikit-learn" environment, and registers the resulting
model as "credit_defaults_model" in the workspace.

Prerequisites (run these first):
  - python azureml/create_environment.py   (registers the environment)
  - optionally python azureml/create_data_asset.py
  - config/azure_config.json filled in (or AZ_* env vars), and `az login`.

Run it with:   python azureml/submit_job.py
"""

from pathlib import Path

from _client import get_ml_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"  # uploaded as the job's code; contains main.py

DATA_URL = (
    "https://azuremlexamples.blob.core.windows.net/datasets/"
    "credit_card/default_of_credit_card_clients.csv"
)
ENV_REFERENCE = "aml-scikit-learn@latest"
REGISTERED_MODEL_NAME = "credit_defaults_model"


def main() -> None:
    ml_client = get_ml_client()
    if ml_client is None:
        return  # No workspace configured -- safe no-op.

    from azure.ai.ml import Input, command

    job = command(
        inputs=dict(
            data=Input(type="uri_file", path=DATA_URL),
            test_train_ratio=0.2,
            learning_rate=0.25,
            registered_model_name=REGISTERED_MODEL_NAME,
        ),
        code=str(SRC_DIR),  # the ./src folder (main.py) is uploaded with the job
        command=(
            "python main.py "
            "--data ${{inputs.data}} "
            "--test_train_ratio ${{inputs.test_train_ratio}} "
            "--learning_rate ${{inputs.learning_rate}} "
            "--registered_model_name ${{inputs.registered_model_name}}"
        ),
        environment=ENV_REFERENCE,
        # No compute specified -> Azure ML uses serverless compute automatically.
        display_name="credit_default_prediction",
    )

    returned = ml_client.create_or_update(job)
    print(f"[ok] Submitted job '{returned.name}'.")
    print(f"     Track it in Azure ML studio: {returned.studio_url}")
    print("     When it completes it registers the model "
          f"'{REGISTERED_MODEL_NAME}' in your workspace.")


if __name__ == "__main__":
    main()
