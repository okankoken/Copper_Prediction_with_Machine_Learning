"""Resumable headline archive research. Never writes production forecasts.

Public publisher metadata and selected FNSPID columns only; no full articles.
Every request has a cached checkpoint and an explicit coverage status.
"""
import argparse
import concurrent.futures
import hashlib
import html
import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import pyarrow.parquet as pq

from src.utils.paths import RAW_DIR

SYMBOLS = ('FCX', 'SCCO', 'BHP', 'RIO', 'TECK', 'HBM', 'TRQ', 'VALE', 'ERO', 'COPX')
FNSPID = {'sabareesh88/FNSPID_nasdaq': '7551d1738dd42480f8b7284e29b94ca361394f46',
          'sabareesh88/FNSPID_external': 'd21e4aab0c439df2d829f9f9aa7e6da260cea4ca'}
SOURCES = [('mining_com', 'mining.com', 'copper', 'en'),
           ('chile_mch', 'mch.cl', 'cobre', 'es'),
           ('chile_mineria', 'mineriachilena.cl', 'cobre', 'es'),
           ('chile_reporteminero', 'reporteminero.cl', 'cobre', 'es'),
           ('peru_rumbo', 'rumbominero.com', 'cobre', 'es'),
           ('peru_gestion', 'gestion.pe', 'cobre minería', 'es'),
           ('peru_andina', 'andina.pe', 'cobre minería', 'es')]


def clean(text):
    return re.sub(r'\s+', ' ', html.unescape(re.sub('<[^>]+>', ' ', text or ''))).strip()


def get_json(url, params=None):
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, headers={'User-Agent': 'CopperNewsResearch/1.0'}, timeout=40)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def timestamp(value):
    return pd.to_datetime(value, utc=True, errors='coerce')


def normalize_record(title, date, url, publisher, language, channel, provenance, available=None):
    date = timestamp(date)
    if pd.isna(date):
        return None
    # Day-only dates are conservatively unavailable until the next UTC day.
    available = timestamp(available) if available else date.normalize() + pd.Timedelta(days=1)
    return dict(title=clean(title), published_at=date.isoformat(), available_at=available.isoformat(),
                url=url or '', publisher=publisher, language=language, channel=channel,
                provenance=provenance, publication_time_verified=False,
                collected_at_utc=datetime.now(timezone.utc).isoformat())


def checkpoint(directory, name, function):
    path = directory / (name + '.json')
    if path.exists():
        data = json.loads(path.read_text())
        if data['status'] == 'SUCCESS':
            return data
    try:
        data = dict(status='SUCCESS', **function())
    except Exception as error:
        data = dict(status='FAILED_NOT_ZERO_NEWS', records=[], error=str(error)[:500])
    path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    print(name, data['status'], len(data.get('records', [])), flush=True)
    return data


def wordpress_page(base, page):
    rows = get_json(base + '/wp-json/wp/v2/posts', dict(search='cobre', per_page=100, page=page,
        _fields='id,date,date_gmt,modified_gmt,title,link'))
    records = []
    for row in rows:
        date = row.get('date_gmt')
        if not date:
            continue
        record = normalize_record(row['title']['rendered'], date + 'Z', row['link'], urlsplit(base).netloc,
                                  'es', 'peru_local', 'publisher_wordpress_metadata')
        if record:
            record['publisher_modified_at'] = row.get('modified_gmt')
            records.append(record)
    return dict(records=records, endpoint=base, page=page, coverage='search result archive; not whole publisher')


def rss_year(source, year, month=None):
    name, domain, keyword, language = source
    start = pd.Timestamp(year=year, month=month or 1, day=1)
    end = start + (pd.offsets.MonthBegin(1) if month else pd.offsets.YearBegin(1))
    query = f'site:{domain} {keyword} after:{start:%Y-%m-%d} before:{end:%Y-%m-%d}'
    response = requests.get('https://news.google.com/rss/search', params={'q': query,
        'hl': 'es-419' if language == 'es' else 'en-US', 'gl': 'CL' if name.startswith('chile') else 'PE' if name.startswith('peru') else 'US',
        'ceid': 'CL:es-419' if name.startswith('chile') else 'PE:es-419' if language == 'es' else 'US:en'}, timeout=35)
    response.raise_for_status()
    records, rejected = [], 0
    for item in ET.fromstring(response.content).findall('./channel/item'):
        date = timestamp(item.findtext('pubDate'))
        # Search engines sometimes ignore date filters. Reject those records.
        if pd.isna(date) or not start.tz_localize('UTC') <= date < end.tz_localize('UTC'):
            rejected += 1
            continue
        record = normalize_record(item.findtext('title'), date, item.findtext('link'), domain, language,
            'chile_local' if name.startswith('chile') else 'peru_local' if name.startswith('peru') else 'mining_com',
            'google_news_historical_index_incomplete')
        if record:
            records.append(record)
    return dict(records=records, query=query, rejected_wrong_year=rejected,
                coverage='capped search index sample; absent items are not zero news')


def nasdaq_symbol(symbol):
    data = get_json('https://api.nasdaq.com/api/news/topic/articlebysymbol',
                    dict(symbol=symbol, limit=500, offset=0)).get('data') or {}
    records = []
    for row in data.get('rows') or []:
        record = normalize_record(row['title'], row['created'], 'https://www.nasdaq.com' + row['url'],
            row.get('publisher', 'Nasdaq'), 'en', 'mining_company', 'nasdaq_recent_capped_500')
        if record:
            record['symbol'] = symbol
            records.append(record)
    return dict(records=records, symbol=symbol, reported_total=data.get('totalrecords'),
                coverage='latest up to 500 per symbol; date query parameters ignored by publisher')


class RangeFile(io.RawIOBase):
    """Read selected Parquet column chunks without downloading entire shards."""
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        return self.position

    def read(self, length=-1):
        length = self.size - self.position if length < 0 else min(length, self.size - self.position)
        if length <= 0:
            return b''
        start, end = self.position, self.position + length - 1
        if length > 32 * 1024 * 1024:
            raise ValueError('Unexpected large range; refusing full article download')
        for attempt in range(3):
            try:
                r = requests.get(self.url, params={'column_range': f'{start}-{end}'},
                    headers={'Range': f'bytes={start}-{end}'}, timeout=40)
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != length:
                    raise ValueError('Server did not honor exact byte range')
                self.position += length
                return r.content
            except (ValueError, requests.RequestException):
                if attempt == 2:
                    raise
                time.sleep(2)


def fnspid_shard(dataset, revision, entry):
    url = f'https://huggingface.co/datasets/{dataset}/resolve/{revision}/{entry["path"]}'
    parquet = pq.ParquetFile(RangeFile(url, entry['size']))
    symbol_index = parquet.schema.names.index('Stock_symbol')
    records, scanned, selected_groups = [], 0, 0
    for index in range(parquet.metadata.num_row_groups):
        statistics = parquet.metadata.row_group(index).column(symbol_index).statistics
        if statistics and statistics.has_min_max and not any(statistics.min <= symbol <= statistics.max for symbol in SYMBOLS):
            continue
        selected_groups += 1
        frame = parquet.read_row_group(index, columns=['Date', 'Article_title', 'Stock_symbol', 'Url']).to_pandas()
        scanned += len(frame)
        for row in frame.loc[frame.Stock_symbol.isin(SYMBOLS)].itertuples(index=False):
            record = normalize_record(row.Article_title, row.Date, row.Url, 'FNSPID publisher archive', 'en',
                                      'mining_company', 'FNSPID_symbol_archive')
            if record:
                record.update(symbol=row.Stock_symbol, dataset=dataset, revision=revision)
                records.append(record)
    return dict(records=records, dataset=dataset, revision=revision, shard=entry['path'],
                selected_groups=selected_groups, scanned_rows=scanned,
                coverage='selected mining company symbols; not all copper news')


def aggregate(directory):
    records, requests_audit = [], []
    for path in sorted(directory.glob('*.json')):
        data = json.loads(path.read_text())
        requests_audit.append(dict(checkpoint=path.name, **{k: v for k, v in data.items() if k != 'records'}))
        records.extend(data.get('records', []))
    frame = pd.DataFrame(records)
    if len(frame):
        frame['published_at'] = pd.to_datetime(frame.published_at, utc=True)
        frame = frame[(frame.published_at >= '2008-01-01') & (frame.published_at <= pd.Timestamp.now(tz='UTC'))]
        frame['normalized_title'] = frame.title.map(lambda x: re.sub(r'[^\w]+', ' ', x.lower()).strip())
        # Collapse exact title syndication within a three-day interval, retain earliest availability.
        frame = frame.sort_values('available_at')
        keep, seen = [], {}
        for index, row in frame.iterrows():
            previous = seen.get(row.normalized_title)
            if previous is None or abs((row.published_at - previous).days) > 3:
                keep.append(index)
                seen[row.normalized_title] = row.published_at
        frame = frame.loc[keep].sort_values('published_at')
        frame['headline_id'] = frame.apply(lambda r: hashlib.sha256((r.normalized_title + str(r.published_at.date())).encode()).hexdigest(), axis=1)
        frame.to_csv(directory.parent / 'headlines.csv', index=False)
        coverage = frame.assign(year=frame.published_at.dt.year).groupby(['channel', 'year']).size().rename('articles').reset_index()
        coverage.to_csv(directory.parent / 'coverage_by_year.csv', index=False)
    manifest = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(), records=len(frame),
        status='RESEARCH_ARCHIVE_INCOMPLETE', requests=requests_audit,
        limitations=['Current archive reconstruction, not point-in-time snapshots',
                    'Original timestamps and historical edits are not independently verified',
                    'Missing coverage must never be interpreted as neutral or zero news',
                    'Search-index sample is not exhaustive; semantic duplicates may remain',
                    'No production forecast or Airflow changes'])
    (directory.parent / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print('AGGREGATED', len(frame), flush=True)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['publishers', 'monthly', 'fnspid', 'aggregate'], default='publishers')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    directory = RAW_DIR / 'news' / 'historical_research' / 'checkpoints'
    directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.mode == 'publishers':
        jobs += [(f'dipromin_{page:03}', lambda p=page: wordpress_page('https://www.dipromin.com', p)) for page in range(1, 30)]
        jobs += [(f'nasdaq_{symbol}', lambda s=symbol: nasdaq_symbol(s)) for symbol in SYMBOLS]
        for source in SOURCES:
            for year in range(2015, 2027):
                jobs.append((f'rss_{source[0]}_{year}', lambda s=source, y=year: rss_year(s, y)))
    elif args.mode == 'monthly':
        for source in SOURCES:
            if source[0] == 'chile_mineria':
                continue
            for period in pd.period_range('2015-01', pd.Timestamp.now().to_period('M'), freq='M'):
                jobs.append((f'rss_{source[0]}_{period}', lambda s=source, p=period: rss_year(s, p.year, p.month)))
    elif args.mode == 'fnspid':
        for dataset, revision in FNSPID.items():
            entries = get_json(f'https://huggingface.co/api/datasets/{dataset}/tree/{revision}', {'recursive': 'true'})
            for entry in entries:
                if entry['path'].endswith('.parquet'):
                    name = dataset.split('/')[-1] + '_' + Path(entry['path']).stem
                    jobs.append((name, lambda d=dataset, r=revision, e=entry: fnspid_shard(d, r, e)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.workers, 3))) as pool:
        list(pool.map(lambda job: checkpoint(directory, *job), jobs))
    aggregate(directory)


if __name__ == '__main__':
    main()
