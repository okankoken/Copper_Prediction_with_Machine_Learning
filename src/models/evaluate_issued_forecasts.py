"""Score forecasts that were actually issued, without rewriting their history."""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.utils.paths import MONTHLY_DIR, PREDICTIONS_DIR, DIAGNOSTICS_DIR


def evaluate(archive_dir, master, as_of):
    actuals = master[["date", "cash_settlement_usd_per_ton"]].copy()
    actuals["forecast_date"] = pd.to_datetime(actuals.pop("date"))
    actuals = actuals.rename(columns={"cash_settlement_usd_per_ton": "actual"})
    actuals = actuals[actuals.forecast_date <= pd.Timestamp(as_of)]
    frames = []
    aborted_path = archive_dir / 'aborted_issues.json'
    aborted = json.loads(aborted_path.read_text()) if aborted_path.exists() else []
    for path in sorted(archive_dir.glob("copper_production_forecast_*.csv")):
        if path.name in aborted:
            continue
        frame = pd.read_csv(path)
        frame["archive_file"] = path.name
        frames.append(frame)
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    issued = pd.concat(frames, ignore_index=True)
    if "production_policy_version" not in issued:
        issued["production_policy_version"] = "legacy_unknown"
    for column in ("forecast_origin", "forecast_date", "generated_at"):
        issued[column] = pd.to_datetime(issued[column], utc=True, format='mixed').dt.tz_localize(None)
    issued = issued[issued.generated_at <= pd.Timestamp(as_of)].copy()
    # A forecast issued during its target month is a nowcast, not an ex-ante forecast.
    month_start = issued.forecast_date.dt.to_period("M").dt.start_time
    next_month = month_start + pd.offsets.MonthBegin(1)
    issued["issue_kind"] = np.where(issued.generated_at < month_start, "FORECAST", "NOWCAST")
    issued["issued_before_target_close"] = issued.generated_at < next_month
    issued = issued.merge(actuals, on="forecast_date", how="left", validate="many_to_one")
    issued["status"] = np.where(issued.actual.isna(), "PENDING", "SCORED")
    issued.loc[~issued.issued_before_target_close, "status"] = "LATE_ISSUE_EXCLUDED"
    issued["error_usd_per_ton"] = issued.final_forecast_price_usd_per_ton - issued.actual
    issued["absolute_percentage_error"] = issued.error_usd_per_ton.abs() / issued.actual * 100
    issued["naive_absolute_percentage_error"] = (
        (issued.origin_price_usd_per_ton - issued.actual).abs() / issued.actual * 100
    )
    issued["direction_correct"] = (
        np.sign(issued.final_forecast_price_usd_per_ton - issued.origin_price_usd_per_ton)
        == np.sign(issued.actual - issued.origin_price_usd_per_ton)
    ).astype("boolean")
    issued.loc[issued.status != "SCORED", "direction_correct"] = pd.NA
    # Earliest issue per origin/horizon is the accountable forecast. Later reruns remain visible.
    issued = issued.sort_values(["generated_at", "archive_file"])
    issued["primary_issue"] = ~issued.duplicated(["production_policy_version", "forecast_origin", "horizon"])
    scored = issued[(issued.status == "SCORED") & issued.primary_issue]
    rows = []
    for (policy, horizon, issue_kind), group in scored.groupby(["production_policy_version", "horizon", "issue_kind"]):
        rows.append({
            "production_policy_version": policy, "horizon": int(horizon), "issue_kind": issue_kind, "observations": len(group),
            "mape_pct": group.absolute_percentage_error.mean(),
            "naive_mape_pct": group.naive_absolute_percentage_error.mean(),
            "mae": group.error_usd_per_ton.abs().mean(),
            "bias": group.error_usd_per_ton.mean(),
            "directional_accuracy_pct": group.direction_correct.mean() * 100,
            "latest_actual_month": str(group.forecast_date.max().date()),
        })
    return issued, pd.DataFrame(rows)


def main():
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    master = pd.read_csv(MONTHLY_DIR / "copper_monthly_master.csv")
    # Never score an incomplete calendar month, even if a partial row is present.
    completed = pd.Timestamp(now).to_period("M").start_time - pd.Timedelta(days=1)
    master = master[pd.to_datetime(master.date) <= completed]
    issued, summary = evaluate(PREDICTIONS_DIR / "archive", master, now)
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    issued.to_csv(DIAGNOSTICS_DIR / "issued_forecast_evaluation.csv", index=False)
    summary.to_csv(DIAGNOSTICS_DIR / "issued_forecast_metrics.csv", index=False)
    report = {"evaluated_at_utc": now.isoformat(), "actuals_as_of": str(completed.date()),
              "actuals_vintage": "current_master; historical publication vintages unavailable",
              "policy": "earliest issue per model policy/origin/horizon; nowcasts separate; late issues excluded",
              "primary_scored": int(((issued.status == "SCORED") & issued.primary_issue).sum()) if not issued.empty else 0}
    (DIAGNOSTICS_DIR / "issued_forecast_evaluation_manifest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
