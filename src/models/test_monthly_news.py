import unittest
import tempfile
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.monthly_news_forecast import monthly_dataset, fit_monthly
from src.models.ten_day_joint_experiment import training_indices, partial_block_mean
from src.models.evaluate_issued_forecasts import evaluate


class MonthlyNewsTests(unittest.TestCase):
    def test_mixed_archive_timestamps_and_aborted_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            base=dict(forecast_origin='2026-10-31',forecast_date='2026-12-31',horizon=2,
                origin_price_usd_per_ton=100.,final_forecast_price_usd_per_ton=105.,production_policy_version='news')
            for name,generated in [('old','2026-11-09 17:11:07.123456'),('new','2026-11-10T18:23:17.543434+00:00'),('aborted','2026-11-08T01:00:00+00:00')]:
                pd.DataFrame([{**base,'generated_at':generated}]).to_csv(root/f'copper_production_forecast_{name}.csv',index=False)
            (root/'aborted_issues.json').write_text(json.dumps(['copper_production_forecast_aborted.csv']))
            master=pd.DataFrame(dict(date=['2026-12-31'],cash_settlement_usd_per_ton=[110.]))
            issued,summary=evaluate(root,master,pd.Timestamp('2027-01-01'))
            self.assertEqual(len(issued),2)
            self.assertEqual(int(issued.primary_issue.sum()),1)
            self.assertEqual(summary.iloc[0].observations,1)

    @classmethod
    def setUpClass(cls):
        dates = pd.bdate_range('2014-01-01','2026-11-09')
        cls.daily = pd.DataFrame(dict(date=dates,cash_settlement_usd_per_ton=100+np.arange(len(dates))*.02,
            copper_3_month_usd_per_ton=100.,copper_stock_ton=1000.))
        months = pd.date_range('2015-01-31','2026-10-31',freq='ME')
        cls.master = pd.DataFrame(dict(date=months,indicator=np.arange(len(months))))
        cls.plan = pd.DataFrame([dict(include=True,output_column='indicator',category='risk',frequency='monthly',availability_rule='same_month')])

    def test_monthly_targets_are_twelve_real_months(self):
        rows,X,Y,metadata = monthly_dataset(self.daily,self.master,self.plan,pd.Timestamp('2026-11-10'),1)
        self.assertEqual(Y.shape,(len(rows),36))
        item=rows.iloc[0]
        month=item['asof'].to_period('M')
        expected=self.daily.set_index('date').cash_settlement_usd_per_ton.loc[(month+1).start_time:(month+1).start_time+pd.Timedelta(days=9)].mean()
        self.assertAlmostEqual(Y[0,3],expected)
        observed=self.daily.set_index('date').cash_settlement_usd_per_ton.loc[month.start_time:item.last_observation]
        self.assertAlmostEqual(sum(item[f"known_sum_{b}"] for b in range(3)),observed.sum())
        self.assertEqual(rows.iloc[-1].last_observation,pd.Timestamp('2026-11-09'))

    def test_training_does_not_use_any_unmatured_month(self):
        rows,X,Y,_=monthly_dataset(self.daily,self.master,self.plan,pd.Timestamp('2026-11-10'),1)
        prices,model,count=fit_monthly('pls_robust',5,rows,X,Y,len(rows)-1,np.arange(X.shape[1]))
        self.assertEqual(prices.shape,(12,))
        self.assertTrue(np.isfinite(prices).all())
        np.testing.assert_allclose(prices,np.average(np.array(model['block_prices']).reshape(12,3),axis=1,weights=model['weights'].reshape(12,3)))
        self.assertGreater(model['training_rows_by_horizon'][0],model['training_rows_by_horizon'][11])


if __name__=='__main__':
    unittest.main()
