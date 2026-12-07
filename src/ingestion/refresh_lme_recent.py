"""Refresh this year's daily LME rows without dropping historical observations."""
import shutil
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.ingestion import ingest_lme
from src.models.refresh_backtests import atomic_csv


def main():
    path = ingest_lme.LME_OUTPUT_FILE
    previous = pd.read_csv(path, parse_dates=['date'])
    ingest_lme.START_YEAR = pd.Timestamp.now().year
    recent = ingest_lme.fetch_lme_copper()
    if recent.date.max() < previous.date.max():
        raise ValueError('Provider latest date regressed')
    required = ['cash_settlement_usd_per_ton','copper_3_month_usd_per_ton','copper_stock_ton']
    if not np.isfinite(recent[required].to_numpy()).all() or (recent[required] <= 0).any().any():
        raise ValueError('Invalid current-year LME records')
    merged = pd.concat([previous,recent],ignore_index=True).drop_duplicates('date',keep='last').sort_values('date')
    archive = path.parent / 'snapshots'
    archive.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    shutil.copy2(path, archive / f'lme_before_news_update_{stamp}.csv')
    atomic_csv(merged,path)
    print('LME_UPDATED',merged.tail(2).to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
