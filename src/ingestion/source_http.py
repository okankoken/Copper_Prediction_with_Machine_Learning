"""Fetch a public source, with a verified original-response snapshot fallback."""
import hashlib
import json
from datetime import datetime, timedelta, timezone

import requests

from src.utils.paths import SOURCE_DIR


def get_public_source(url, **kwargs):
    try:
        response = requests.get(url, **kwargs)
        response.raise_for_status()
        return response
    except requests.RequestException:
        digest = hashlib.sha256(url.encode('utf-8')).hexdigest()
        directory = SOURCE_DIR / 'http_snapshots'
        metadata_path = directory / f'{digest}.json'
        content_path = directory / f'{digest}.body'
        if not metadata_path.exists() or not content_path.exists():
            raise
        metadata = json.loads(metadata_path.read_text(encoding='utf-8-sig'))
        content = content_path.read_bytes()
        if metadata['source_url'] != url or metadata['sha256'] != hashlib.sha256(content).hexdigest():
            raise ValueError('Original-source snapshot verification failed')
        fetched_at = datetime.fromisoformat(metadata['fetched_at_utc'].replace('Z', '+00:00'))
        age = datetime.now(timezone.utc) - fetched_at
        if not timedelta(hours=-1) <= age <= timedelta(days=7):
            raise ValueError('Original-source snapshot must be refreshed; maximum age is seven days')
        print(f"[INFO] Original-source snapshot {url}, fetched {metadata['fetched_at_utc']}", flush=True)
        response = requests.Response()
        response.status_code = 200
        response.url = url
        response._content = content
        response.encoding = 'utf-8'
        response.headers['Content-Type'] = metadata.get('content_type', '')
        return response
