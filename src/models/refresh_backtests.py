"""Extend retrospective backtests to newly matured targets; never rewrite issued forecasts.

Uses current-vintage feature data, so this is explicitly NOT a real-time vintage test.
Existing retrospective rows are retained; progress is checkpointed in .refresh/.
"""
import json
import os
import shutil
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.models import generate_production_forecast as production
from src.models.backtest_arima import fit_best_arima
from src.utils.paths import DIAGNOSTICS_DIR, FEATURES_DIR, MONTHLY_DIR

FILES = {
    "naive": "naive_backtest_predictions.csv",
    "arima": "arima_backtest_predictions.csv",
    "sarimax": "sarimax_backtest_predictions.csv",
    "linear": "linear_models_ridge_elasticnet_backtest_predictions.csv",
}


def atomic_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def main():
    warnings.filterwarnings("ignore")
    df = pd.read_csv(FEATURES_DIR / "copper_multi_horizon_features.csv")
    for column in ["date"] + [f"target_date_h{h}" for h in range(1, 13)]:
        df[column] = pd.to_datetime(df[column])
    df = df.sort_values("date").reset_index(drop=True)
    master = pd.read_csv(MONTHLY_DIR / "copper_monthly_master.csv", parse_dates=["date"])
    cutoff = min(master.date.max(), pd.Timestamp.now().to_period("M").start_time - pd.Timedelta(days=1))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    backup = DIAGNOSTICS_DIR / f"before_refresh_{stamp}"
    backup.mkdir(parents=True)
    stage = DIAGNOSTICS_DIR / ".refresh"
    stage.mkdir(exist_ok=True)
    input_hash = __import__("hashlib").sha256((FEATURES_DIR / "copper_multi_horizon_features.csv").read_bytes()).hexdigest()
    marker = stage / "input_sha256.txt"
    reuse = marker.exists() and marker.read_text() == input_hash
    marker.write_text(input_hash)
    for family, name in FILES.items():
        source = DIAGNOSTICS_DIR / name
        shutil.copy2(source, backup / name)
        checkpoint = stage / name
        existing = pd.read_csv(checkpoint if reuse and checkpoint.exists() else source)
        for column in ("origin_date", "target_date"):
            existing[column] = pd.to_datetime(existing[column])
        pending = []
        models = ["ridge", "elasticnet"] if family == "linear" else [family]
        windows = [None] if family == "naive" else [5, 8, 10]
        for model in models:
            for window in windows:
                current = existing[existing.model == model]
                if window is not None:
                    current = current[current.training_window_years == window]
                keys = set(zip(current.horizon, current.origin_date))
                for h in range(1, 13):
                    eligible = df[(df.date >= "2025-01-31") & df[f"target_h{h}"].notna()
                                  & (df[f"target_date_h{h}"] <= cutoff)]
                    for _, row in eligible.iterrows():
                        origin = row.date
                        if (h, origin) in keys:
                            continue
                        details = {}
                        if model == "naive":
                            predicted = float(row[production.ORIGIN_PRICE_COLUMN])
                        elif model == "arima":
                            training = master[(master.date >= origin - pd.DateOffset(years=window))
                                              & (master.date <= origin)].set_index("date").cash_settlement_usd_per_ton.asfreq("ME")
                            if len(training) < 36:
                                continue
                            fitted, order, aic = fit_best_arima(training)
                            predicted = float(np.asarray(fitted.get_forecast(steps=h).predicted_mean)[-1])
                            details = {"training_rows": len(training), "arima_order": str(order), "aic": aic}
                        elif model == "sarimax":
                            predicted, details = production.predict_sarimax(df, origin, h, window)
                        else:
                            predicted, details = production.predict_linear(df, df[df.date == origin], origin, h, model, window)
                        if not np.isfinite(predicted) or predicted <= 0:
                            raise ValueError(f"Invalid prediction: {model} {window} {origin} H{h}")
                        actual = float(row[f"target_h{h}"])
                        pending.append({"model": model, "training_window_years": window,
                                        "horizon": h, "origin_date": origin,
                                        "target_date": row[f"target_date_h{h}"],
                                        "origin_price": row[production.ORIGIN_PRICE_COLUMN],
                                        "actual": actual, "prediction": predicted, "error": predicted - actual,
                                        "evaluation_vintage": "current_features_retrospective", **details})
                        atomic_csv(pd.concat([existing, pd.DataFrame(pending)], ignore_index=True), checkpoint)
                        print(f"REFRESH {model} {window}y H{h} {origin.date()} -> {actual:.2f} / {predicted:.2f}", flush=True)
        if not pending:
            atomic_csv(existing, checkpoint)
    # All four families must succeed before operational inputs change.
    for name in FILES.values():
        frame = pd.read_csv(stage / name)
        atomic_csv(frame, DIAGNOSTICS_DIR / name)
    report = {"completed_at_utc": stamp, "actuals_through": str(cutoff.date()),
              "input_sha256": input_hash, "backup": str(backup),
              "limitation": "Retrospective current-vintage features, not historical release vintages"}
    (DIAGNOSTICS_DIR / "backtest_refresh_manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
