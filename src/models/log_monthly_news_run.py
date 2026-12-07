"""Log the monthly news policy without borrowing legacy model metrics."""
import json
import os
from datetime import datetime, timezone

import mlflow
import pandas as pd

from src.utils.paths import DIAGNOSTICS_DIR, PREDICTIONS_DIR


def main():
    forecast = pd.read_csv(PREDICTIONS_DIR / 'copper_production_forecast_latest.csv')
    learning = json.loads((PREDICTIONS_DIR / 'production_learning_manifest_latest.json').read_text())
    if not set(forecast.production_policy_version).issubset({'monthly_news_joint_ml_v1','monthly_news_horizon_ml_v1','monthly_news_blocks_ml_v1'}):
        raise ValueError('Unexpected forecast policy')
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    mlflow.set_experiment('Copper_Prediction_with_Machine_Learning')
    with mlflow.start_run(run_name='copper_monthly_news_' + forecast.generated_at.iloc[0]) as run:
        mlflow.log_params({k: learning[k] for k in ('production_policy_version','selected_model','training_rows',
            'base_features','news_features','retained_features','headline_records','corpus_sha256','code_sha256')})
        mlflow.set_tags({'forecast_origin':forecast.forecast_origin.iloc[0], 'news_policy':learning['production_policy_version'],
                        'confidence':'LOW', 'metric_source':'monthly_news_chronological_backtest'})
        for row in forecast.itertuples(index=False):
            mlflow.log_metrics({f'H{row.horizon}_forecast_usd':row.final_forecast_price_usd_per_ton,
                f'H{row.horizon}_mape_pct':row.backtest_mape_pct, f'H{row.horizon}_rmse':row.backtest_rmse,
                f'H{row.horizon}_observations':row.backtest_observations})
        for name in ('copper_production_forecast_latest.csv','copper_production_model_details_latest.csv',
                     'copper_production_metrics_latest.csv','production_learning_manifest_latest.json'):
            mlflow.log_artifact(str(PREDICTIONS_DIR / name), artifact_path='production')
        if learning['production_policy_version'] == 'monthly_news_blocks_ml_v1':
            mlflow.log_artifact(str(PREDICTIONS_DIR / 'copper_production_blocks_latest.csv'), artifact_path='production')
        for name in ('manifest.json','backtest_metrics.csv','selection_on_2025.csv','feature_dictionary.csv','monthly_news_model.joblib',
                     'current_feature_contributions.csv','current_family_contributions.csv'):
            mlflow.log_artifact(str(DIAGNOSTICS_DIR / 'monthly_news' / name), artifact_path='monthly_news')
        for name in ('manifest.json','news_incremental_evidence.csv','source_ablation_evidence.csv','tone_classifier_validation.csv'):
            mlflow.log_artifact(str(DIAGNOSTICS_DIR / 'news_history_experiment' / name), artifact_path='news_research')
        run_id = run.info.run_id
    now = datetime.now(timezone.utc)
    manifest = dict(generated_at_utc=now.isoformat(), forecast_origin=forecast.forecast_origin.iloc[0],
        generated_at=forecast.generated_at.iloc[0], project='Copper_Prediction_with_Machine_Learning',
        origin_price_usd_per_ton=float(forecast.origin_price_usd_per_ton.iloc[0]),
        input_snapshots=learning.get('input_snapshots',{}),
        production_policy_version=learning['production_policy_version'], mlflow_run_id=run_id,
        metric_source='monthly_news_chronological_backtest', learning_metadata=learning,
        horizons=12, forecast_generated_at=forecast.generated_at.iloc[0])
    text = json.dumps(manifest, indent=2)
    stamp = now.strftime('%Y%m%dT%H%M%S')
    (PREDICTIONS_DIR / 'archive' / f'production_run_manifest_{forecast.forecast_origin.iloc[0]}_{stamp}.json').write_text(text)
    (PREDICTIONS_DIR / 'production_run_manifest_latest.json').write_text(text)
    print('MLFLOW_MONTHLY_NEWS_RUN', run_id, flush=True)


if __name__ == '__main__':
    main()
