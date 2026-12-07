"""Refresh prices/news, evaluate issued forecasts, and publish monthly news ML.

Run after master/features construction. The lock covers the entire operation.
Operational CSV files are restored if a step fails; run archives remain intact.
"""
import fcntl
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.utils.paths import DIAGNOSTICS_DIR, PREDICTIONS_DIR


def main():
    root = Path(__file__).resolve().parents[2]
    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    lock = (DIAGNOSTICS_DIR / ".monthly_model_update.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    backup = DIAGNOSTICS_DIR / f"before_monthly_update_{stamp}"
    backup.mkdir()
    paths = list(DIAGNOSTICS_DIR.glob("*.csv")) + list(PREDICTIONS_DIR.glob("*latest.csv"))
    paths += list(PREDICTIONS_DIR.glob("*latest.json"))
    paths += [DIAGNOSTICS_DIR / "adaptive_selection_state.json",
              DIAGNOSTICS_DIR / "adaptive_production_policy.json"]
    saved = {}
    for index, path in enumerate(paths):
        if path.exists():
            dest = backup / f"{index}_{path.name}"
            shutil.copy2(path, dest)
            saved[path] = dest
    steps = ["src.models.evaluate_issued_forecasts", "src.ingestion.refresh_lme_recent", "src.ingestion.refresh_monthly_news",
             "src.models.news_history_experiment", "src.models.monthly_news_forecast",
             "src.models.explain_monthly_news_forecast",
             "src.models.evaluate_issued_forecasts"]
    report = {"started_at_utc": stamp, "backup": str(backup), "steps": steps}
    archive = PREDICTIONS_DIR / 'archive'
    existing_issues = {path.name for path in archive.glob('copper_production_forecast_*.csv')}
    try:
        for step in steps:
            print(f"START {step}", flush=True)
            subprocess.run([sys.executable, "-u", "-m", step], cwd=root, check=True)
        report["status"] = "SUCCESS"
    except Exception:
        aborted_file = archive / 'aborted_issues.json'
        aborted = set(json.loads(aborted_file.read_text())) if aborted_file.exists() else set()
        aborted.update(path.name for path in archive.glob('copper_production_forecast_*.csv') if path.name not in existing_issues)
        aborted_file.write_text(json.dumps(sorted(aborted), indent=2))
        for path, source in saved.items():
            shutil.copy2(source, path)
        for state in (PREDICTIONS_DIR / "copper_production_blocks_latest.csv",
                      DIAGNOSTICS_DIR / "adaptive_selection_state.json",
                      DIAGNOSTICS_DIR / "adaptive_production_policy.json",
                      PREDICTIONS_DIR / "production_learning_manifest_latest.json"):
            if state not in saved and state.exists():
                state.unlink()
        report["status"] = "FAILED_OPERATIONAL_FILES_RESTORED"
        raise
    finally:
        report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        (DIAGNOSTICS_DIR / "monthly_model_update_manifest.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
