# Credit Card Default — Azure ML Sample Project

A runnable sample that reproduces the three Azure Machine Learning (SDK v2)
"get started" tutorials end-to-end, on one dataset, with one goal: train a
binary classifier that predicts whether a customer **defaults on next month's
credit-card payment**.

It mirrors:

1. [Upload, access, and explore your data](https://learn.microsoft.com/en-us/azure/machine-learning/tutorial-explore-data) → **Stage 1**
2. [Model development on a cloud workstation](https://learn.microsoft.com/en-us/azure/machine-learning/tutorial-cloud-workstation) → **Stage 2**
3. [Train a model](https://learn.microsoft.com/en-us/azure/machine-learning/tutorial-train-model) → **Stage 3**

It is **hybrid**: Stages 1, 2, and a "local mode" of Stage 3 run on your
machine with **no Azure account**. Stage 3 also includes ready-to-use Azure ML
scripts that submit a real cloud job once you point them at a workspace.

---

## What each stage does

| Stage | Script | Mirrors | Needs Azure? |
|-------|--------|---------|--------------|
| 1 — Data prep | `src/prepare_data.py` | explore-data | No |
| 2 — Local training | `src/train_local.py` (or `notebooks/develop.ipynb`) | cloud-workstation | No |
| 3 — Training script | `src/main.py` | train-model | No (runs locally too) |
| 3 — Cloud job | `azureml/*.py` | train-model | Yes |

- **Stage 1** downloads the UCI "default of credit card clients" CSV, cleans it
  (handles the two-header quirk with `header=1`, drops the `ID` column, renames
  the label to `default`), and writes `data/cleaned-credit-card.parquet`.
- **Stage 2** trains a `GradientBoostingClassifier` and an `AdaBoostClassifier`
  with **MLflow autologging** into a local `./mlruns` store so you can compare
  them with `mlflow ui`.
- **Stage 3** is the training script the cloud command job runs. It is
  self-contained and runs **locally** too (great for validating before submit).
  The `azureml/` scripts register a data asset + environment and submit the
  command job that trains and **registers the model** in your workspace.

---

## Project layout

```
.
├── environment/
│   ├── conda.yaml            # PRIMARY local dev env (use this)
│   └── conda-azureml.yaml    # env registered IN Azure ML for the cloud job
├── config/
│   └── azure_config.example.json   # copy -> azure_config.json, fill in IDs
├── data/                     # downloaded CSV + cleaned Parquet (gitignored)
├── src/
│   ├── prepare_data.py       # Stage 1
│   ├── train_local.py        # Stage 2
│   └── main.py               # Stage 3 training script (local + cloud)
├── azureml/
│   ├── _client.py            # builds MLClient from config; safe no-op if unset
│   ├── create_data_asset.py  # Stage 3: register data asset
│   ├── create_environment.py # Stage 3: register environment
│   └── submit_job.py         # Stage 3: submit the command job
├── notebooks/develop.ipynb   # interactive version of Stage 2
├── requirements.txt          # pip fallback (conda is primary)
└── .gitignore
```

---

## Setup (conda)

> Conda is the primary path. If you don't have it, install
> [Miniconda](https://docs.conda.io/en/latest/miniconda.html) first.
> (A `requirements.txt` + venv fallback is also provided.)

```powershell
conda env create -f environment/conda.yaml
conda activate credit-defaults
```

---

## Run the local stages (no Azure needed)

From the project root, with the `credit-defaults` env active:

```powershell
# Stage 1 — download + clean + write Parquet
python src/prepare_data.py

# Stage 2 — train two models with MLflow autologging
python src/train_local.py

# Compare the two runs in a browser
mlflow ui      # then open http://127.0.0.1:5000

# Stage 3 (local mode) — prove the cloud job script works before submitting
python src/main.py --data data/cleaned-credit-card.parquet --registered_model_name credit_defaults_model
```

You can also open `notebooks/develop.ipynb` and pick the **credit-defaults**
kernel to do Stage 2 interactively.

---

## Run Stage 3 against a real Azure ML workspace (optional)

1. Copy the config template and fill in your IDs:
   ```powershell
   copy config\azure_config.example.json config\azure_config.json
   ```
   Find the values in [Azure ML studio](https://ml.azure.com) → select your
   workspace → click the workspace name in the top-right toolbar.
   (Or set env vars `AZ_SUBSCRIPTION_ID`, `AZ_RESOURCE_GROUP`, `AZ_WORKSPACE_NAME`.)

2. Sign in:
   ```powershell
   az login
   ```

3. Register the environment, (optionally) the data asset, then submit the job:
   ```powershell
   python azureml/create_environment.py
   python azureml/create_data_asset.py      # optional
   python azureml/submit_job.py
   ```

The submit script prints a **studio URL** to watch the job. When it finishes it
registers `credit_defaults_model` in your workspace model registry.

> The `azureml/` scripts safely no-op with guidance if no workspace config is
> present, so they never error during local-only use.

---

## Notes / deviations from the tutorials

- **Python & library versions:** the tutorials pin `python=3.8` and EOL package
  versions (e.g. `scikit-learn=0.24.2`, `mlflow==2.8.0`) that no longer install
  cleanly. `environment/conda.yaml` uses **Python 3.11** with current versions
  for local dev; `environment/conda-azureml.yaml` stays closer to the original
  pins for the cloud job (layered on a curated Azure ML base image).
- **Compute instance / VS Code attach:** those tutorial steps are Azure ML
  *studio UI* actions. This project substitutes local scripts for the "cloud
  workstation" experience and the `azureml/` command job for the cloud training.
- **Dataset:** pulled from the public Azure ML examples blob — no auth, ~30k rows.

---

## Dataset

UCI "default of credit card clients": 23 explanatory features (credit limit,
demographics, past payment history, bill/payment amounts) and one binary label,
`default` (1 = defaulted next month, 0 = did not).
