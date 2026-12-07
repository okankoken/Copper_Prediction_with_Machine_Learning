import unittest
from unittest.mock import patch, Mock

import numpy as np
import pandas as pd

from src.ingestion.collect_copper_news_history import normalize_record, rss_year
from src.models.news_history_experiment import window_features, EVENTS, bh_adjust, score_headlines
from src.models.ten_day_joint_experiment import build_dataset


class HistoricalNewsTests(unittest.TestCase):
    def test_options_strike_is_not_a_mine_strike(self):
        class Tone:
            classes_ = np.array([0, 1, 2])
            def predict_proba(self, text):
                return np.tile([.2, .6, .2], (len(text), 1))
        frame = pd.DataFrame(dict(title=['Most active equity options and strikes', 'Union calls for strike at Chile mine'],
            published_at=['2026-11-05'] * 2, available_at=['2026-11-06'] * 2))
        result = score_headlines(frame, Tone())
        self.assertEqual(result.event_disruption.tolist(), [0., 1.])

    def test_day_only_publication_is_not_available_same_day(self):
        row = normalize_record('Copper strike', '2026-11-09', '', 'test', 'en', 'mining_com', 'test')
        self.assertEqual(row['available_at'], '2026-11-10T00:00:00+00:00')

    def test_search_engine_wrong_date_is_rejected(self):
        xml = b'<rss><channel><item><title>Copper</title><pubDate>Fri, 09 Jan 2015 07:00:00 GMT</pubDate></item><item><title>Wrong year</title><pubDate>Wed, 09 Jan 2019 07:00:00 GMT</pubDate></item></channel></rss>'
        response = Mock(content=xml)
        with patch('src.ingestion.collect_copper_news_history.requests.get', return_value=response):
            result = rss_year(('mining_com', 'mining.com', 'copper', 'en'), 2015, 1)
        self.assertEqual(len(result['records']), 1)
        self.assertEqual(result['rejected_wrong_year'], 1)

    def test_future_news_cannot_change_origin_features(self):
        frame = pd.DataFrame(dict(available_at=pd.to_datetime(['2026-11-05', '2026-11-10']),
            copper_explicit=[True, True], channel=['mining_com'] * 2, tone_net=[.2, -1.],
            **{'event_' + event: [0., 1.] for event in EVENTS}))
        current = window_features(frame, '2026-11-06')
        prior = window_features(frame.iloc[:1], '2026-11-06')
        for key in current:
            self.assertTrue((np.isnan(current[key]) and np.isnan(prior[key])) or current[key] == prior[key], key)
        self.assertEqual(current['news_mining_com_30d_lag0m_tone_net'], .2)

    def test_missing_archive_is_not_neutral_tone(self):
        frame = pd.DataFrame(dict(available_at=pd.to_datetime([]), copper_explicit=pd.Series(dtype=bool),
            channel=pd.Series(dtype=str), tone_net=pd.Series(dtype=float),
            **{'event_' + event: pd.Series(dtype=float) for event in EVENTS}))
        values = window_features(frame, '2026-11-06')
        self.assertTrue(np.isnan(values['news_peru_local_30d_lag0m_tone_net']))
        self.assertEqual(values['news_peru_local_30d_lag0m_coverage_present'], 0.)

    def test_multiple_testing_adjustment(self):
        np.testing.assert_allclose(bh_adjust([.01, .04, .03]), [.03, .04, .04])

    def test_newer_decision_date_uses_same_price_delay_in_history(self):
        dates = pd.bdate_range('2014-01-01', '2026-11-06')
        daily = pd.DataFrame(dict(date=dates, cash_settlement_usd_per_ton=100 + np.arange(len(dates)),
            copper_3_month_usd_per_ton=100., copper_stock_ton=1000.))
        months = pd.date_range('2015-01-31', '2026-10-31', freq='ME')
        master = pd.DataFrame(dict(date=months, indicator=np.arange(len(months))))
        plan = pd.DataFrame([dict(include=True, output_column='indicator', category='risk', frequency='monthly', availability_rule='same_month')])
        rows, _, _, _, _, _, _ = build_dataset(daily, master, plan, decision_date='2026-11-10', price_delay_days=4)
        self.assertEqual(rows.iloc[-1]['asof'], pd.Timestamp('2026-11-10'))
        self.assertEqual(rows.iloc[-1].last_observation, pd.Timestamp('2026-11-06'))
        self.assertEqual(rows.iloc[-1].estimated_remaining_weekdays, 2)
        self.assertTrue((rows.last_observation <= rows['asof'] - pd.Timedelta(days=4)).all())


if __name__ == '__main__':
    unittest.main()
