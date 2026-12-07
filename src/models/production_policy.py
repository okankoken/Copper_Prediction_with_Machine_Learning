"""Validated blend configuration shared by forecast, backtest and logging."""
import json

from src.utils.paths import DIAGNOSTICS_DIR


def h1_elasticnet_weight():
    path = DIAGNOSTICS_DIR / "adaptive_production_policy.json"
    weight = float(json.loads(path.read_text())["h1_elasticnet_weight"]) if path.exists() else 0.5
    if weight not in (0.0, 0.25, 0.5, 0.75, 1.0):
        raise ValueError(f"Invalid validated H1 weight: {weight}")
    return weight
