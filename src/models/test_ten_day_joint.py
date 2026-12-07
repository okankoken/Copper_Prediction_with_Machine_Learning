import unittest

import numpy as np
import pandas as pd

from src.models.ten_day_joint_experiment import block_id, block_dates, CoverageImputer, TrainingWinsorizer, training_indices, make_estimator, partial_block_mean


class TenDayJointTests(unittest.TestCase):
    def test_partial_block_keeps_observed_prices(self):
        self.assertAlmostEqual(partial_block_mean(500., 5, 90., 2), 680 / 7)
        self.assertEqual(partial_block_mean(500., 5, 999., 0), 100.)

    def test_calendar_blocks_have_real_month_ends(self):
        for date, start, end in (("2026-01-31", "2026-01-21", "2026-01-31"),
                                 ("2024-02-29", "2024-02-21", "2024-02-29"),
                                 ("2026-11-10", "2026-11-01", "2026-11-10"),
                                 ("2026-11-11", "2026-11-11", "2026-11-20")):
            self.assertEqual(block_dates(block_id(date)), (pd.Timestamp(start), pd.Timestamp(end)))
        self.assertEqual(block_dates(block_id("2026-12-31") + 1)[0], pd.Timestamp("2027-01-01"))

    def test_no_unmatured_target_enters_training(self):
        rows = pd.DataFrame({"asof": pd.to_datetime(["2026-01-06", "2026-02-06", "2026-03-06"]),
                             "last_label_end": pd.to_datetime(["2026-03-31", "2026-04-30", "2026-05-31"])})
        target = np.ones((3, 9))
        np.testing.assert_array_equal(training_indices(rows, target, pd.Timestamp("2026-04-06"), 5), [0])

    def test_coverage_and_imputation_use_training_only(self):
        train = np.array([[1., np.nan], [2., np.nan], [3., 100.]])
        fitted = CoverageImputer().fit(train)
        np.testing.assert_array_equal(fitted.keep_, [True, False])
        np.testing.assert_allclose(fitted.transform([[np.nan, 999999]]), [[2.]])

    def test_winsorization_is_learned_on_training_inputs_not_forecast_prices(self):
        train = np.arange(100.).reshape(-1, 1)
        fitted = TrainingWinsorizer().fit(train)
        np.testing.assert_allclose(fitted.transform([[10000.]]), [[98.01]])
        np.testing.assert_allclose(TrainingWinsorizer(False).fit(train).transform([[10000.]]), [[10000.]])

    def test_joint_model_produces_nine_distinct_targets(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(90, 20))
        y = np.column_stack([X[:, 0] * (i + 1) + X[:, 1] + i for i in range(9)])
        for kind in ("ridge_raw", "ridge_robust", "pls_robust"):
            predicted = make_estimator(kind).fit(X, y).predict(X[:1])
            self.assertEqual(predicted.shape, (1, 9))
            self.assertTrue(np.isfinite(predicted).all())
            self.assertGreater(np.ptp(predicted[0]), 1)


if __name__ == "__main__":
    unittest.main()
