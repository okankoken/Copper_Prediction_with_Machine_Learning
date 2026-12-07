"""Exact additive attribution for the current monthly news ML forecast."""
import json

import joblib
import numpy as np
import pandas as pd

from src.models.monthly_news_forecast import monthly_dataset
from src.models.news_history_experiment import score_headlines, window_features
from src.models.ten_day_joint_experiment import partial_block_mean
from src.utils.paths import DIAGNOSTICS_DIR, PREDICTIONS_DIR


def main():
    output = DIAGNOSTICS_DIR / 'monthly_news'
    manifest = json.loads((output / 'manifest.json').read_text())
    snapshots = manifest['input_snapshots']
    daily = pd.read_csv(snapshots['lme_copper_daily.csv']['path'],parse_dates=['date'])
    master = pd.read_csv(snapshots['copper_monthly_master.csv']['path'],parse_dates=['date'])
    plan = pd.read_csv(snapshots['master_feature_plan.csv']['path'])
    decision = pd.Timestamp(manifest['decision_date'])
    rows,base,_,_ = monthly_dataset(daily,master,plan,decision,(decision-daily.date.max()).days)
    tone = joblib.load(snapshots['financial_tone_model.joblib']['path'])
    headlines = score_headlines(pd.read_csv(manifest['news_snapshot'],low_memory=False),tone)
    news = pd.DataFrame([window_features(headlines,decision)])
    X = np.column_stack([base[[-1]],news])
    models = joblib.load(output / 'monthly_news_model.joblib')['block_models']
    all_features=pd.read_csv(output/'feature_dictionary.csv')
    forecast=pd.read_csv(PREDICTIONS_DIR/'copper_production_forecast_latest.csv').sort_values('horizon')
    result=[]
    first=rows.iloc[-1]
    for h in range(12):
        baseline_sum = 0.
        combined = np.zeros(len(all_features))
        weight_sum = 0.
        for block in range(h*3, h*3+3):
            known = first[f'known_days_{block}']
            unknown = first[f'unknown_days_{block}']
            baseline_sum += first[f'known_sum_{block}']
            weight_sum += known + unknown
            if not unknown:
                continue
            model = models[block]
            pipe = model.regressor_
            z = pipe[:-1].transform(X)[0]
            coef = np.asarray(pipe.named_steps['model'].coef_).ravel() * model.transformer_.scale_[0]
            center = np.asarray(pipe.named_steps['model'].predict(np.zeros((1,len(z))))).reshape(1,-1)
            reference = model.transformer_.inverse_transform(center).ravel()[0]
            effects = coef*z
            baseline = first.origin_price*np.exp(reference/100)
            total = effects.sum()
            multiplier = baseline*np.expm1(total/100)/total if abs(total)>1e-10 else baseline/100
            baseline_sum += baseline*unknown
            combined[pipe.named_steps['coverage'].keep_] += effects*multiplier*unknown
        contribution = combined/weight_sum
        reference_price = baseline_sum/weight_sum
        if not np.isclose(reference_price+contribution.sum(),forecast.iloc[h].final_forecast_price_usd_per_ton,atol=1e-5):
            raise ValueError('USD attribution does not reconstruct published monthly forecast')
        for j,item in all_features.iterrows():
            result.append(dict(**item.to_dict(), horizon=h+1, forecast_date=forecast.iloc[h].forecast_date,
                               contribution_usd=contribution[j],reference_price=reference_price))
    result=pd.DataFrame(result)
    result.to_csv(output/'current_feature_contributions.csv',index=False)
    result.groupby(['horizon','family']).contribution_usd.sum().reset_index().to_csv(output/'current_family_contributions.csv',index=False)
    print('MONTHLY_ATTRIBUTION_RECONSTRUCTED_H1_H12',flush=True)


if __name__=='__main__':
    main()
