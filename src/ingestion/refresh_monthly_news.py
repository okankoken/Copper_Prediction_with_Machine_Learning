"""Append fresh publisher snapshots without discarding historical checkpoints."""
import concurrent.futures
import json
from datetime import datetime, timezone

import pandas as pd

from src.ingestion.collect_copper_news_history import (
    SYMBOLS, SOURCES, RAW_DIR, checkpoint, nasdaq_symbol, rss_year, wordpress_page, aggregate,
)


def refresh_periods(headlines, publisher, now):
    current = pd.Timestamp(now).tz_localize(None).to_period('M')
    dates = pd.to_datetime(headlines.loc[headlines.publisher.eq(publisher), 'published_at'], utc=True, errors='coerce')
    dates = dates[dates <= pd.Timestamp(now)]
    start = dates.max().tz_localize(None).to_period('M') if dates.notna().any() else current - 1
    return pd.period_range(start, current, freq='M')


def main():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    now = datetime.now(timezone.utc)
    directory = RAW_DIR / 'news/historical_research/checkpoints'
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory.parent / 'headlines.csv'
    headlines = pd.read_csv(archive, usecols=['publisher', 'published_at']) if archive.exists() else pd.DataFrame(columns=['publisher', 'published_at'])
    jobs = [(f'refresh_{stamp}_nasdaq_{s}', lambda s=s: nasdaq_symbol(s)) for s in SYMBOLS]
    for source in SOURCES:
        if source[0] == 'chile_mineria':
            continue
        for period in refresh_periods(headlines, source[1], now):
            jobs.append((f'refresh_{stamp}_{source[0]}_{period}',
                         lambda source=source, period=period: rss_year(source, period.year, period.month)))
    jobs += [(f'refresh_{stamp}_dipromin', lambda: wordpress_page('https://www.dipromin.com', 1))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda job: checkpoint(directory, *job), jobs))
    successes = sum(item['status'] == 'SUCCESS' for item in results)
    if not successes:
        raise RuntimeError('All current news requests failed; refusing to treat absence as neutral')
    frame = aggregate(directory)
    report = dict(generated_at_utc=now.isoformat(), successful_requests=successes,
                  failed_requests=len(results)-successes, headlines=len(frame),
                  failed_checkpoints=[job[0] for job, result in zip(jobs, results)
                                      if result['status'] != 'SUCCESS'],
                  status='SUCCESS' if successes == len(results) else 'PARTIAL_SOURCE_FAILURE',
                  latest_publication=str(frame.published_at.max()))
    (directory.parent / 'refresh_latest.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
