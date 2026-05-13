"""data_hub/features/config_loader.py — load feature computation spec from YAML."""
import os
import yaml


def load_features_config(path: str | None = None) -> dict:
    if path is None:
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "config", "features", "default.yaml",
        )
    with open(path) as f:
        return yaml.safe_load(f)
