"""
Shared helper for the Azure ML (SDK v2) scripts in this folder.

Builds an MLClient handle to your workspace from EITHER:
  - config/azure_config.json   (copy from config/azure_config.example.json), or
  - environment variables AZ_SUBSCRIPTION_ID / AZ_RESOURCE_GROUP / AZ_WORKSPACE_NAME

Authentication uses DefaultAzureCredential (works after `az login`), falling
back to an interactive browser prompt if needed.

If no config is found, get_ml_client() returns None and prints guidance --
this keeps the Azure scripts safe to run before you've set anything up.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config" / "azure_config.json"

# Placeholder values copied from the .example file -- treated as "not set".
_PLACEHOLDERS = {"<SUBSCRIPTION_ID>", "<RESOURCE_GROUP>", "<AML_WORKSPACE_NAME>", "", None}


def load_config() -> Optional[dict]:
    """Return {subscription_id, resource_group, workspace_name} or None."""
    # 1) Environment variables take precedence.
    env = {
        "subscription_id": os.environ.get("AZ_SUBSCRIPTION_ID"),
        "resource_group": os.environ.get("AZ_RESOURCE_GROUP"),
        "workspace_name": os.environ.get("AZ_WORKSPACE_NAME"),
    }
    if all(v not in _PLACEHOLDERS for v in env.values()):
        return env

    # 2) Otherwise read config/azure_config.json.
    if CONFIG_FILE.exists():
        cfg = json.loads(CONFIG_FILE.read_text())
        picked = {k: cfg.get(k) for k in ("subscription_id", "resource_group", "workspace_name")}
        if all(v not in _PLACEHOLDERS for v in picked.values()):
            return picked

    return None


def get_ml_client():
    """Build and return an MLClient, or None if config/credentials are missing."""
    cfg = load_config()
    if cfg is None:
        print("[azure] No workspace config found. Azure steps are skipped.")
        print("        To enable them:")
        print("          1) copy config/azure_config.example.json -> config/azure_config.json")
        print("          2) fill in subscription_id / resource_group / workspace_name")
        print("          3) run `az login`")
        return None

    # Imported lazily so the local stages don't require azure-ai-ml installed.
    from azure.ai.ml import MLClient
    from azure.identity import DefaultAzureCredential, InteractiveBrowserCredential

    try:
        credential = DefaultAzureCredential()
        credential.get_token("https://management.azure.com/.default")
    except Exception:
        credential = InteractiveBrowserCredential()

    client = MLClient(
        credential=credential,
        subscription_id=cfg["subscription_id"],
        resource_group_name=cfg["resource_group"],
        workspace_name=cfg["workspace_name"],
    )
    print(f"[azure] MLClient ready for workspace '{cfg['workspace_name']}'.")
    return client
