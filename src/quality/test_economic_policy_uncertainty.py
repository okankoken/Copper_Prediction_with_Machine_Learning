import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.ingestion.ingest_economic_policy_uncertainty import SOURCE_URL
from src.quality import quality_economic_policy_uncertainty as quality


class ProviderDelayTests(unittest.TestCase):
    def test_warning_requires_matching_recent_official_download(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'epu.csv'
            period = pd.Timestamp.today().to_period('M') - 5
            frame = pd.DataFrame({'date': [period.start_time], **{
                name: [100.] for name in quality.EXPECTED_COLUMNS[1:]}})
            frame.to_csv(path, index=False)
            metadata = dict(source_url=SOURCE_URL, latest_period=str(period),
                fetched_at_utc=datetime.now(timezone.utc).isoformat(),
                output_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            sidecar = path.with_suffix('.source.json')
            with patch.object(quality, 'DATA_FILE', path), patch.object(quality, 'results', []):
                quality.check_freshness(frame)
                self.assertTrue(all(row['status'] == 'FAIL' for row in quality.results))
                sidecar.write_text(json.dumps(metadata), encoding='utf-8')
                quality.results.clear()
                quality.check_freshness(frame)
                self.assertTrue(all(row['status'] == 'WARNING' for row in quality.results))
                path.write_text('changed contents', encoding='utf-8')
                self.assertFalse(quality.verified_provider_delay(period))
                path.write_text(frame.to_csv(index=False), encoding='utf-8')
                metadata['output_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                metadata['fetched_at_utc'] = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
                sidecar.write_text(json.dumps(metadata), encoding='utf-8')
                self.assertFalse(quality.verified_provider_delay(period))

    def test_extended_provider_delay_still_fails(self):
        period = pd.Timestamp.today().to_period('M') - 7
        frame = pd.DataFrame({'date': [period.start_time], **{
            name: [100.] for name in quality.EXPECTED_COLUMNS[1:]}})
        with patch.object(quality, 'verified_provider_delay', return_value=True), patch.object(quality, 'results', []):
            quality.check_freshness(frame)
            self.assertTrue(all(row['status'] == 'FAIL' for row in quality.results))


if __name__ == '__main__':
    unittest.main()
