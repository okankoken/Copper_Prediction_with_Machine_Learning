"""Train three price targets per month and publish their weighted monthly means."""
import hashlib
import json
import shutil
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src.ingestion.ingest_copper_company_stocks import INFRASTRUCTURE_COMPANIES
from src.models.news_history_experiment import score_headlines, window_features
from src.models.ten_day_joint_experiment import build_dataset, block_id, block_dates, make_estimator, partial_block_mean, training_indices
from src.models.refresh_backtests import atomic_csv
from src.utils.paths import RAW_DIR, MARKET_RAW_DIR, MONTHLY_DIR, CONFIG_DIR, DIAGNOSTICS_DIR, PREDICTIONS_DIR

POLICY = 'monthly_news_blocks_ml_v1'
METRIC_SOURCE = 'monthly_news_chronological_backtest'


def monthly_dataset(daily, master, plan, decision, delay):
    rows, X, _, metadata, _, _, _ = build_dataset(daily, master, plan, decision_date=decision, price_delay_days=delay, allow_empty_block=True)
    mask = rows.block.mod(3).eq(block_id(decision) % 3)
    rows, X = rows[mask].reset_index(drop=True), X[mask]
    prices = daily.set_index('date').cash_settlement_usd_per_ton.sort_index()
    last = prices.index.max()
    targets, extras = [], []
    for index, item in rows.iterrows():
        month = item['asof'].to_period('M')
        known = prices.loc[month.start_time:item.last_observation]
        month_end = month.end_time.normalize()
        remaining = np.busday_count((item.last_observation + pd.Timedelta(days=1)).date(),
                                    (month_end + pd.Timedelta(days=1)).date())
        rows.loc[index, 'month_actual'] = prices.loc[month.start_time:month_end].mean() if month_end <= last else np.nan
        extras.append([np.log(known.mean() / item.origin_price) * 100, len(known), remaining])
        labels = []
        for block in range(36):
            begin, end = block_dates(block_id(month.start_time) + block)
            observed = prices.loc[begin:min(end, item.last_observation)]
            unknown_start = max(begin, item.last_observation + pd.Timedelta(days=1))
            unknown_days = max(0, int(np.busday_count(unknown_start.date(), (end + pd.Timedelta(days=1)).date())))
            rows.loc[index, f'known_sum_{block}'] = observed.sum()
            rows.loc[index, f'known_days_{block}'] = len(observed)
            rows.loc[index, f'unknown_days_{block}'] = unknown_days
            labels.append(prices.loc[unknown_start if unknown_days else begin:end].mean() if end < last else np.nan)
        targets.append(labels)
    extra_names = ['known_month_mean_vs_price', 'known_month_days', 'remaining_month_weekdays']
    metadata = pd.concat([metadata, pd.DataFrame([dict(feature=n, source='copper_daily_history', family='own_history',
        lag_months=0, transform=n) for n in extra_names])], ignore_index=True)
    return rows, np.column_stack([X, extras]), np.asarray(targets, float), metadata


def fit_monthly(kind, years, rows, X, targets, index, columns):
    item = rows.iloc[index]
    models, counts, values = [], [], []
    block_prices = []
    for block in range(36):
        label_end = rows['asof'].dt.to_period('M').map(
            lambda month: block_dates(block_id(month.start_time) + block)[1])
        training = np.flatnonzero((rows['asof'] < item['asof']) & (rows['asof'] >= item['asof'] - pd.DateOffset(years=years))
            & label_end.le(item.last_observation) & np.isfinite(targets[:,block]))
        known_days = item[f'known_days_{block}']
        unknown_days = item[f'unknown_days_{block}']
        if not unknown_days:
            models.append(None)
            counts.append(0)
            block_prices.append(item[f'known_sum_{block}'] / known_days)
            continue
        if len(training) < 24:
            raise ValueError(f'Insufficient matured samples for block {block+1}: {len(training)}')
        y = np.log(targets[training,block] / rows.origin_price.to_numpy()[training]) * 100
        model = make_estimator(kind)
        model.fit(X[training][:, columns], y.reshape(-1,1))
        prediction = item.origin_price * np.exp(np.asarray(model.predict(X[[index]][:,columns])).ravel()[0] / 100)
        block_prices.append(partial_block_mean(item[f'known_sum_{block}'], known_days, prediction, unknown_days))
        models.append(model)
        counts.append(len(training))
    weights = np.array([item[f'known_days_{b}'] + item[f'unknown_days_{b}'] for b in range(36)])
    price = np.average(np.array(block_prices).reshape(12,3), axis=1, weights=weights.reshape(12,3))
    if not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError('Invalid monthly forecast')
    month_counts = [min(n for n in counts[b:b+3] if n) if any(counts[b:b+3]) else 0 for b in range(0,36,3)]
    fitted = dict(block_models=models, training_rows_by_horizon=month_counts, block_prices=block_prices, weights=weights)
    return price, fitted, min(month_counts)


def main():
    warnings.filterwarnings('ignore', category=UserWarning)
    output = DIAGNOSTICS_DIR / 'monthly_news'
    output.mkdir(parents=True, exist_ok=True)
    decision = pd.Timestamp.now(tz='Europe/Istanbul').normalize().tz_localize(None)
    daily = pd.read_csv(MARKET_RAW_DIR / 'lme_copper_daily.csv', parse_dates=['date'])
    master = pd.read_csv(MONTHLY_DIR / 'copper_monthly_master.csv', parse_dates=['date'])
    master = master[master.date < decision.to_period('M').start_time]
    plan = pd.read_csv(CONFIG_DIR / 'master_feature_plan.csv')
    delay = (decision - daily.date.max()).days
    if not 0 <= delay <= 10:
        raise ValueError('Price data stale by more than ten calendar days or dated in future')
    rows, base, targets, metadata = monthly_dataset(daily, master, plan, decision, delay)
    corpus = RAW_DIR / 'news/historical_research/headlines.csv'
    tone_path = DIAGNOSTICS_DIR / 'news_history_experiment/financial_tone_model.joblib'
    frame = score_headlines(pd.read_csv(corpus, low_memory=False), joblib.load(tone_path))
    news = pd.DataFrame([window_features(frame, date) for date in rows['asof']])
    X = np.column_stack([base, news])
    all_columns, base_columns = np.arange(X.shape[1]), np.arange(base.shape[1])
    configs = [('news_pls_5y', 'pls_robust', 5, all_columns), ('news_pls_8y', 'pls_robust', 8, all_columns),
               ('news_pls_10y', 'pls_robust', 10, all_columns), ('news_ridge_5y', 'ridge_robust', 5, all_columns),
               ('without_news_pls_5y', 'pls_robust', 5, base_columns),
               ('without_news_pls_8y', 'pls_robust', 8, base_columns),
               ('without_news_pls_10y', 'pls_robust', 10, base_columns),
               ('without_news_ridge_5y', 'ridge_robust', 5, base_columns)]
    infrastructure = np.flatnonzero(metadata.source.isin(INFRASTRUCTURE_COMPANIES))
    if len(infrastructure):
        comparison_columns = np.setdiff1d(all_columns, infrastructure)
        configs += [('without_infrastructure_' + name, kind, years, comparison_columns)
                    for name, kind, years, _ in configs if name.startswith('news_')]
    actual_months = daily.set_index("date").cash_settlement_usd_per_ton.resample("ME").mean()
    actual_months = actual_months[actual_months.index < decision.to_period("M").start_time]
    predictions, fits = [], {}
    for name, kind, years, columns in configs:
        for index in rows.index[rows['asof'] >= f'{decision.year-1}-01-01']:
            values, fitted, count = fit_monthly(kind, years, rows, X, targets, index, columns)
            item = rows.iloc[index]
            for h, value in enumerate(values):
                end = (item['asof'].to_period('M') + h).end_time.normalize()
                predictions.append(dict(model=name, asof=item['asof'], horizon=h+1, target_date=end,
                    prediction=value, actual=actual_months.get(end, np.nan),
                    origin_price=item.origin_price, training_rows=fitted['training_rows_by_horizon'][h]))
            if index == rows.index[-1]:
                fits[name] = (fitted, columns, count)
        print('MONTHLY_FITTED', name, flush=True)
    history = pd.DataFrame(predictions)
    history['evidence_type'] = 'retrospective_reconstruction'
    archive = PREDICTIONS_DIR / 'archive'
    aborted_file = archive / 'aborted_issues.json'
    aborted = set(json.loads(aborted_file.read_text())) if aborted_file.exists() else set()
    issued_frames = []
    for path in sorted(archive.glob('monthly_news_candidates_*.csv')):
        issued = pd.read_csv(path)
        if 'production_policy_version' not in issued or set(issued.production_policy_version) != {POLICY}:
            continue
        if not issued.empty and issued.source_forecast_archive.iloc[0] in aborted:
            continue
        for column in ('asof','target_date','generated_at'):
            issued[column] = pd.to_datetime(issued[column], format='mixed', utc=True).dt.tz_localize(None)
        issued = issued[(issued['asof'] < decision) & (issued.generated_at < issued.target_date.dt.to_period('M').dt.start_time)]
        issued_frames.append(issued)
    if issued_frames:
        issued = pd.concat(issued_frames).sort_values('generated_at').drop_duplicates(['model','asof','horizon'],keep='first').set_index(['model','asof','horizon'])
        patched = history.set_index(['model','asof','horizon'])
        overlap = patched.index.intersection(issued.index)
        patched.loc[overlap,'prediction'] = issued.loc[overlap,'prediction']
        patched.loc[overlap,'evidence_type'] = 'actually_issued_candidate'
        history = patched.reset_index()
    history.to_csv(output / 'backtest_predictions.csv', index=False)
    development = history[history.target_date.lt(f'{decision.year}-01-01') & history.target_date.ge(f'{decision.year-1}-01-01') & history.actual.notna() & history.horizon.isin([2, 3])
                          & history.model.str.startswith('news_')].copy()
    development['loss'] = (development.prediction - development.actual).abs()
    chosen = development.groupby('model').loss.mean().idxmin()
    development.groupby('model').loss.mean().to_csv(output / 'selection_on_2025.csv')
    current = history[history['asof'].eq(decision) & history.model.eq(chosen)].sort_values('horizon')
    if len(current) != 12:
        raise ValueError('Expected twelve monthly horizons')
    metrics = []
    for h, group in history[history.model.eq(chosen) & history.actual.notna() & history.target_date.ge(f'{decision.year}-01-01')].groupby('horizon'):
        error = group.prediction - group.actual
        metrics.append(dict(horizon=h, observations=len(group), mape_pct=(error.abs()/group.actual).mean()*100,
            rmse=np.sqrt((error**2).mean()), bias=error.mean(), mae=error.abs().mean(),
            directional_accuracy_pct=(np.sign(group.prediction-group.origin_price)==np.sign(group.actual-group.origin_price)).mean()*100,
            baseline_mape_pct=((group.origin_price-group.actual).abs()/group.actual).mean()*100))
    metrics = pd.DataFrame(metrics).set_index('horizon')
    metrics.to_csv(output / 'backtest_metrics.csv')
    fitted, columns, count = fits[chosen]
    joblib.dump(fitted, output / 'monthly_news_model.joblib')
    dictionary = pd.concat([metadata, pd.DataFrame([dict(feature=n, source=n, family='news', lag_months=np.nan,
        transform='headline_window') for n in news])], ignore_index=True)
    dictionary.to_csv(output / 'feature_dictionary.csv', index=False)
    rows.to_csv(output / 'origin_calendar.csv', index=False)
    pd.DataFrame(targets).to_csv(output / 'monthly_training_targets.csv', index=False)
    # Existing publisher schema remains intact for Streamlit, evaluator and MLflow.
    forecast = pd.read_csv(PREDICTIONS_DIR / 'copper_production_forecast_latest.csv').sort_values('horizon').reset_index(drop=True).astype(object)
    details = pd.read_csv(PREDICTIONS_DIR / 'copper_production_model_details_latest.csv').sort_values('horizon').reset_index(drop=True).astype(object)
    now = datetime.now(timezone.utc)
    origin = decision.to_period('M').start_time - pd.Timedelta(days=1)
    origin_price = float(master.sort_values('date').cash_settlement_usd_per_ton.iloc[-1])
    retained_sets = [dictionary.iloc[columns].loc[np.logical_or.reduce([
        model.regressor_.named_steps['coverage'].keep_ for model in fitted['block_models'][b:b+3] if model is not None
    ], axis=0) if any(model is not None for model in fitted['block_models'][b:b+3]) else []] for b in range(0,36,3)]
    retained = pd.concat(retained_sets).drop_duplicates('feature')
    previous = origin_price
    for index, item in current.reset_index(drop=True).iterrows():
        h, price = int(item.horizon), float(item.prediction)
        retained_h = retained_sets[h-1]
        count_h = fitted['training_rows_by_horizon'][h-1]
        metric = metrics.loc[h]
        common = dict(generated_at=now.isoformat(), forecast_origin=str(origin.date()), horizon=h,
            forecast_date=str(item.target_date.date()), production_policy_version=POLICY,
            production_expert=chosen, model='horizon_monthly_news_' + chosen, selected_backtest_winner=chosen,
            training_window_years=int(chosen.split('_')[-1][:-1]))
        values = dict(**common, origin_price_usd_per_ton=origin_price, raw_forecast_price_usd_per_ton=price,
            anchor_forecast_price_usd_per_ton=price, final_forecast_price_usd_per_ton=price,
            direct_weight=1., anchor_left_horizon=h, anchor_right_horizon=h,
            change_usd_from_origin=price-origin_price, change_pct_from_origin=(price/origin_price-1)*100,
            month_over_month_change_pct=(price/previous-1)*100,
            direction_vs_origin='UP' if price > origin_price else 'DOWN', mom_direction='UP' if price > previous else 'DOWN',
            backtest_observations=int(metric.observations), backtest_mape_pct=metric.mape_pct,
            backtest_rmse=metric.rmse, backtest_bias=metric.bias, backtest_directional_accuracy_pct=metric.directional_accuracy_pct,
            baseline_backtest_mape_pct=metric.baseline_mape_pct, backtest_metric_source=METRIC_SOURCE,
            naive_weight=0., active_expert_weights=json.dumps({chosen:1.}), confidence_flag='LOW',
            confidence_reason='LIMITED_RETROSPECTIVE_EVIDENCE_AND_NEWS_ARCHIVE_COVERAGE',
            evaluation_type='NOWCAST' if h == 1 else 'FORECAST', curve_method='trading_day_weighted_three_periods',
            news_as_of=decision.date().isoformat(), price_as_of=str(daily.date.max().date()))
        for key, value in values.items():
            forecast.loc[index, key] = value
        for key, value in {**common, 'training_rows':count_h, 'training_rows_min':count_h, 'training_rows_max':count_h,
                           'training_windows_years':str(common['training_window_years']), 'selected_feature_count':len(retained_h),
                           'selected_features':'|'.join(retained_h.feature), 'best_params':json.dumps({'chosen_on_2025':chosen,'news_features':len(news.columns),'target':'three_period_means'}),
                           'active_expert_weights':json.dumps({chosen:1.}), 'h1_naive_weight':0., 'h1_elasticnet_weight':np.nan,
                           'h1_naive_prediction':np.nan,'h1_signal_prediction':np.nan,'h1_signal_model':None}.items():
            details.loc[index, key] = value
        previous = price
    production_metrics = forecast[['horizon','forecast_date','production_expert','production_policy_version','confidence_flag','evaluation_type']].copy()
    for destination, source in {'final_forecast_usd_per_ton':'final_forecast_price_usd_per_ton','raw_forecast_usd_per_ton':'raw_forecast_price_usd_per_ton',
        'production_backtest_mape_pct':'backtest_mape_pct','production_backtest_rmse':'backtest_rmse','production_backtest_bias':'backtest_bias',
        'production_directional_accuracy_pct':'backtest_directional_accuracy_pct','production_backtest_observations':'backtest_observations',
        'production_metric_source':'backtest_metric_source','baseline_backtest_mape_pct':'baseline_backtest_mape_pct',
        'mom_change_pct':'month_over_month_change_pct','change_pct_from_origin':'change_pct_from_origin','mom_direction':'mom_direction',
        'direction_vs_origin':'direction_vs_origin','naive_weight':'naive_weight'}.items():
        production_metrics[destination] = forecast[source]
    stamp = f'{origin:%Y-%m-%d}_{now:%Y%m%dT%H%M%S}'
    archive = PREDICTIONS_DIR / 'archive'
    archive.mkdir(exist_ok=True)
    for name, table in [('copper_production_forecast', forecast), ('copper_production_model_details', details), ('copper_production_metrics', production_metrics)]:
        table.to_csv(archive / f'{name}_{stamp}.csv', index=False, mode='x')
    candidates = history[history['asof'].eq(decision) & history.model.str.startswith('news_')].copy()
    candidates['generated_at'] = now.isoformat()
    candidates['production_policy_version'] = POLICY
    candidates['source_forecast_archive'] = f'copper_production_forecast_{stamp}.csv'
    candidates.to_csv(archive / f'monthly_news_candidates_{stamp}.csv',index=False,mode='x')
    snapshots = output / 'input_snapshots' / stamp
    snapshots.mkdir(parents=True,exist_ok=False)
    block_rows = []
    for block, value in enumerate(fitted['block_prices']):
        begin, end = block_dates(block_id(decision.to_period('M').start_time) + block)
        block_rows.append(dict(generated_at=now.isoformat(), horizon=block//3+1, period_start=begin.date(),
            period_end=end.date(), price_usd_per_ton=value, trading_days=int(fitted['weights'][block]),
            observed_days=int(rows.iloc[-1][f'known_days_{block}'])))
    blocks = pd.DataFrame(block_rows)
    blocks.to_csv(archive / f'copper_production_blocks_{stamp}.csv', index=False, mode='x')
    atomic_csv(blocks, PREDICTIONS_DIR / 'copper_production_blocks_latest.csv')
    snapshot_metadata = {}
    for source in (MONTHLY_DIR/'copper_monthly_master.csv', MARKET_RAW_DIR/'lme_copper_daily.csv', CONFIG_DIR/'master_feature_plan.csv',tone_path):
        shutil.copy2(source,snapshots/source.name)
        snapshot_metadata[source.name] = dict(path=str(snapshots/source.name),sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    pd.read_csv(corpus,low_memory=False).to_csv(snapshots/'headlines.csv.gz',index=False,compression='gzip')
    shutil.copy2(output/'monthly_news_model.joblib',snapshots/'monthly_news_model.joblib')
    manifest = dict(production_policy_version=POLICY, generated_at_utc=now.isoformat(), forecast_origin=str(origin.date()),
        decision_date=str(decision.date()), price_asof=str(daily.date.max().date()), source_learning_version='monthly_news_blocks_v1',
        selected_model=chosen, selected_on=f'{decision.year-1} H2/H3 matured monthly targets; {decision.year} diagnostics only',
        training_rows=count, base_features=base.shape[1], news_features=news.shape[1], retained_features=len(retained),
        training_rows_by_horizon=fitted['training_rows_by_horizon'],
        headline_records=len(frame), corpus_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
        input_snapshots=snapshot_metadata, news_snapshot=str(snapshots/'headlines.csv.gz'),
        prior_issued_candidate_rows=int(history.evidence_type.eq('actually_issued_candidate').sum()),
        confidence='LOW; retrospective results do not establish superiority', naive_weight=0.,
        current_month='partial nowcast; observed monthly trading days fixed',
        actual_feedback='issued archives scored by evaluate_issued_forecasts; retrain on matured labels each run',
        training_windows_years=[5,8,10], curve_method='three learned periods per month, weighted by trading days')
    text = json.dumps(manifest, indent=2)
    (archive / f'production_learning_manifest_{stamp}.json').write_text(text)
    (output / 'manifest.json').write_text(text)
    for name, table in [('copper_production_forecast', forecast), ('copper_production_model_details', details), ('copper_production_metrics', production_metrics)]:
        atomic_csv(table, PREDICTIONS_DIR / f'{name}_latest.csv')
    (PREDICTIONS_DIR / 'production_learning_manifest_latest.json').write_text(text)
    print(forecast[['horizon','forecast_date','final_forecast_price_usd_per_ton','evaluation_type']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
