"""
Azure ML Stage 3b - Register the job environment.

Mirrors the "Create a job environment" step of tutorial-train-model. Registers
a custom environment named "aml-scikit-learn" built from a curated Azure ML base
image plus the conda spec in environment/conda-azureml.yaml. The Stage 3 command
job runs inside this environment.

Prerequisites:
  - config/azure_config.json filled in (or AZ_* env vars), and `az login`.

Run it with:   python azureml/create_environment.py
"""

from pathlib import Path

from _client import get_ml_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONDA_FILE = PROJECT_ROOT / "environment" / "conda-azureml.yaml"

ENV_NAME = "aml-scikit-learn"
BASE_IMAGE = "mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest"


def main() -> None:
    ml_client = get_ml_client()
    if ml_client is None:
        return  # No workspace configured -- safe no-op.

    from azure.ai.ml.entities import Environment

    job_env = Environment(
        name=ENV_NAME,
        description="Custom environment for the Credit Card Defaults job.",
        tags={"scikit-learn": "latest"},
        conda_file=str(CONDA_FILE),
        image=BASE_IMAGE,
    )
    registered = ml_client.environments.create_or_update(job_env)
    print(f"[ok] Environment '{registered.name}' registered, version "
          f"{registered.version}.")
    print(f"     The job references it as '{registered.name}@latest'.")


if __name__ == "__main__":
    main()
