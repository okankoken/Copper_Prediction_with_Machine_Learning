"""Financial-tone ML + multilingual event indicators + purged copper forecasts.

Experimental only. No sentiment is converted to a hand-set USD price adjustment.
"""
import hashlib
import io
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import joblib
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

from src.models.ten_day_joint_experiment import build_dataset, fit_predict, prediction_rows, score, bootstrap_gain, partial_block_mean
from src.utils.paths import RAW_DIR, DIAGNOSTICS_DIR, MARKET_RAW_DIR, MONTHLY_DIR, CONFIG_DIR

EVENTS = {
    'disruption': r'\b(strike|strikes|blockade|shutdown|outage|huelga|huelgas|bloqueo|bloqueos|paro|paraliza\w*|paralizaci[oó]n)\b',
    'resolution': r'\b(resume\w*|reopen\w*|agreement|resolved|acuerdo|reanuda\w*|reinicia\w*|desbloqueo)\b',
    'supply_expansion': r'\b(expansion|expansi[oó]n|ramp.up|new mine|nueva mina|aument\w* producci[oó]n|production growth)\b',
    'supply_cut': r'\b(production cut|output cut|cuts output|lower output|recort\w*|menor producci[oó]n|ca[ií]da de.*producci[oó]n)\b',
    'tightness': r'\b(shortage|tight supply|deficit|d[eé]ficit|escasez|premiums|primas|bajos inventarios)\b',
    'china': r'\b(china|chinese|chino|china|chinos)\b',
    'policy': r'\b(tariff\w*|arancel\w*|stimulus|est[ií]mulo\w*|regulat\w*|regulaci[oó]n|permit\w*|permiso\w*)\b',
    'price_reaction': r'\b(price\w*|precio\w*|rally|rebound\w*|cotizaci[oó]n|cotiza\w*)\b',
    'forecast_opinion': r'\b(forecast\w*|predict\w*|outlook|pron[oó]stico\w*|proyecta\w*|prev[eé]\w*|perspectiva\w*)\b',
}
GROUPS = ('copper_explicit', 'mining_company', 'mining_com', 'chile_local', 'peru_local')


def tone_model(output):
    cache = RAW_DIR / 'news' / 'historical_research' / 'financial_phrasebank_en_es.parquet'
    if not cache.exists():
        response = requests.get('https://huggingface.co/datasets/NickyNicky/financial_phrasebank_traslate_En_Es/resolve/main/data/train-00000-of-00001.parquet', timeout=40)
        response.raise_for_status()
        cache.write_bytes(response.content)
    labelled = pd.read_parquet(cache).dropna().drop_duplicates('sentence_en')
    groups = labelled.sentence_en.map(lambda s: re.sub(r'\W+', ' ', re.sub(r'\d+', 'NUMBER', s.lower())).strip())
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(labelled, groups=groups))

    def examples(indices):
        current = labelled.iloc[indices]
        return pd.concat([current.sentence_en, current.sentence_es]).tolist(), np.tile(current.label.to_numpy(), 2)

    def classifier():
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=24000,
            sublinear_tf=True, strip_accents='unicode'), LogisticRegression(C=2, class_weight='balanced', max_iter=500))

    model = classifier()
    text, labels = examples(train)
    model.fit(text, labels)
    rows = []
    for language in ('en', 'es'):
        actual = labelled.iloc[test].label
        predicted = model.predict(labelled.iloc[test]['sentence_' + language])
        rows.append(dict(language=language, test_examples=len(test), macro_f1=f1_score(actual, predicted, average='macro'),
                         balanced_accuracy=balanced_accuracy_score(actual, predicted),
                         majority_accuracy=actual.value_counts(normalize=True).max()))
    pd.DataFrame(rows).to_csv(output / 'tone_classifier_validation.csv', index=False)
    model = classifier()
    text, labels = examples(np.arange(len(labelled)))
    model.fit(text, labels)
    joblib.dump(model, output / 'financial_tone_model.joblib')
    (output / 'tone_model_manifest.json').write_text(json.dumps(dict(
        method='TFIDF unigram/bigram balanced logistic regression; 0 negative, 1 neutral, 2 positive',
        training_data='Financial PhraseBank with community machine-translated Spanish parallel text',
        training_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(), training_pairs=len(labelled),
        validation='grouped by normalized English sentence before adding translations; no parallel translation leakage',
        limitations=['Financial tone is not copper price direction', 'Spanish is machine-translated, not locally annotated',
                     'Headline-domain and local-news calibration are not validated',
                     'Retrospective text model; no claim model existed at historical forecast dates']), indent=2))
    return model


def score_headlines(frame, model):
    frame = frame.copy()
    for column in ('published_at', 'available_at'):
        frame[column] = pd.to_datetime(frame[column], utc=True).dt.tz_localize(None)
    probabilities = model.predict_proba(frame.title.fillna(''))
    frame['tone_positive'] = probabilities[:, list(model.classes_).index(2)]
    frame['tone_negative'] = probabilities[:, list(model.classes_).index(0)]
    frame['tone_net'] = frame.tone_positive - frame.tone_negative
    for name, pattern in EVENTS.items():
        frame['event_' + name] = frame.title.str.contains(pattern, case=False, regex=True).astype(float)
    options = frame.title.str.contains(r'\b(options?|strike price|equity options)\b', case=False, regex=True)
    physical = frame.title.str.contains(r'\b(mine|miners|workers|union|labor|huelga|bloqueo|sindicato|mineros)\b', case=False, regex=True)
    frame.loc[options & ~physical, 'event_disruption'] = 0.
    frame['copper_explicit'] = frame.title.str.contains(r'\b(copper|cobre|cupr[ií]fer\w*)\b', case=False, regex=True)
    return frame.sort_values('available_at')


def window_features(frame, asof, windows=(30, 90), lags=(0, 1, 3)):
    """Only records conservatively available by asof can enter any window."""
    values = {}
    for group in GROUPS:
        subset = frame[frame.copper_explicit] if group == 'copper_explicit' else frame[frame.channel.eq(group)]
        for lag in lags:
            cutoff = pd.Timestamp(asof) - pd.DateOffset(months=lag)
            for days in windows:
                current = subset[(subset.available_at <= cutoff) & (subset.available_at > cutoff - pd.Timedelta(days=days))]
                prefix = f'news_{group}_{days}d_lag{lag}m'
                # Count is observed archive records, never a claim about total news volume.
                values[prefix + '_observed_log_count'] = np.log1p(len(current))
                values[prefix + '_coverage_present'] = float(bool(len(current)))
                values[prefix + '_tone_net'] = current.tone_net.mean() if len(current) else np.nan
                for event in EVENTS:
                    values[prefix + '_' + event + '_share'] = current['event_' + event].mean() if len(current) else np.nan
    return values


def bh_adjust(pvalues):
    pvalues = np.asarray(pvalues, float)
    order = np.argsort(pvalues)
    ordered = pvalues[order] * len(pvalues) / np.arange(1, len(pvalues) + 1)
    result = np.empty(len(pvalues))
    result[order] = np.minimum.accumulate(ordered[::-1])[::-1].clip(0, 1)
    return result


def lag_research(monthly, master):
    prices = master.set_index('date').cash_settlement_usd_per_ton
    prices.index = prices.index.to_period('M')
    returns = np.log(prices).diff() * 100
    features = monthly.set_index('date')
    features.index = features.index.to_period('M')
    records = []
    # Fixed prior-2025 discovery prevents selecting the best lag on the 2026 test period.
    for feature in features:
        if 'coverage' in feature or 'observed_log_count' in feature:
            continue
        for lag in range(1, 13):
            sample = pd.concat([features[feature].rename('x'), returns.shift(-lag).rename('y'), returns.rename('same')], axis=1).dropna(subset=['x', 'y'])
            sample = sample[(sample.index + lag) < pd.Period('2025-01')]
            if len(sample) < 36 or sample.x.nunique() < 3:
                continue
            correlation, pvalue = spearmanr(sample.x, sample.y)
            same = sample.dropna(subset=['same'])
            records.append(dict(indicator=feature, best_lead_months=lag, lead_correlation=correlation,
                same_month_correlation=spearmanr(same.x, same.same).statistic if len(same) > 2 else np.nan,
                observations=len(sample), nominal_p=pvalue,
                interpretation='Exploratory association; overlapping series and archive selection remain'))
    table = pd.DataFrame(records)
    if len(table):
        table['fdr_q'] = bh_adjust(table.nominal_p)
        table['abs_correlation'] = table.lead_correlation.abs()
        table['lead_advantage'] = table.abs_correlation - table.same_month_correlation.abs()
    return table


def main():
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    warnings.filterwarnings('ignore', category=UserWarning)
    output = DIAGNOSTICS_DIR / 'news_history_experiment'
    output.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / 'news' / 'historical_research'
    frame = pd.read_csv(archive / 'headlines.csv', low_memory=False)
    model = tone_model(output)
    frame = score_headlines(frame, model)
    frame.to_csv(output / 'scored_headlines.csv', index=False)
    frame.sort_values('published_at').groupby('channel', group_keys=False).tail(40)[
        ['published_at', 'available_at', 'title', 'publisher', 'channel', 'url', 'tone_net']
    ].to_csv(output / 'latest_headline_review.csv', index=False)
    daily = pd.read_csv(MARKET_RAW_DIR / 'lme_copper_daily.csv', parse_dates=['date'])
    master = pd.read_csv(MONTHLY_DIR / 'copper_monthly_master.csv', parse_dates=['date'])
    plan = pd.read_csv(CONFIG_DIR / 'master_feature_plan.csv')
    decision = pd.Timestamp.now(tz='Europe/Istanbul').normalize().tz_localize(None)
    last_price = daily.date.max()
    delay = (decision - last_price).days
    rows, X, targets, metadata, audit, blocks, phase = build_dataset(daily, master, plan,
        decision_date=decision, price_delay_days=delay, allow_empty_block=True)
    news = pd.DataFrame([window_features(frame, date) for date in rows['asof']])
    news.to_csv(output / 'news_features_at_origins.csv', index=False)
    dictionary = pd.concat([metadata, pd.DataFrame([dict(feature=column, source=column,
        family='news', lag_months=int(re.search(r'_lag(\d+)m', column).group(1)),
        transform='observed_archive_window') for column in news])], ignore_index=True)
    dictionary.to_csv(output / 'feature_dictionary.csv', index=False)
    rows.to_csv(output / 'origin_calendar.csv', index=False)
    monthly = pd.DataFrame([dict(date=period.to_timestamp(), **window_features(frame, period.to_timestamp()))
        for period in pd.period_range('2015-01', decision.to_period('M'), freq='M')])
    monthly.to_csv(output / 'monthly_news_features.csv', index=False)
    lags = lag_research(monthly, master)
    lags.to_csv(output / 'news_lead_lag_all_tests.csv', index=False)
    if len(lags):
        lags.sort_values('abs_correlation', ascending=False).drop_duplicates('indicator').to_csv(output / 'news_best_leads.csv', index=False)
    augmented = np.column_stack([X, news.to_numpy(float)])
    all_columns = np.arange(augmented.shape[1])
    base_columns = np.arange(X.shape[1])
    configurations = [('baseline_pls_5y', 'pls_robust', 5, base_columns),
                      ('news_pls_5y', 'pls_robust', 5, all_columns),
                      ('news_ridge_5y', 'ridge_robust', 5, all_columns)]
    predictions = []
    for label, kind, years, columns in configurations:
        for index in rows.index[rows['asof'] >= '2025-01-01']:
            prices, fitted, count = fit_predict(kind, years, rows, augmented, targets, index, columns)
            predictions.extend(prediction_rows(prices, rows.iloc[index], targets[index], label, count))
        print('FITTED', label, flush=True)
    # Simple baselines are diagnostics, never substituted for the requested ML forecast.
    own_columns = np.flatnonzero(metadata.family.eq('own_history'))
    for index in rows.index[rows['asof'] >= '2025-01-01']:
        prices, _, count = fit_predict('ridge_robust', 5, rows, augmented, targets, index, own_columns)
        predictions.extend(prediction_rows(prices, rows.iloc[index], targets[index], 'diagnostic_own_history', count))
        item = rows.iloc[index]
        prices = np.full(9, item.origin_price)
        prices[0] = partial_block_mean(item.observed_current_block_sum, item.observed_current_block_days,
                                      item.origin_price, item.estimated_remaining_weekdays)
        predictions.extend(prediction_rows(prices, item, targets[index], 'diagnostic_last_price', 0))
    predictions = pd.DataFrame(predictions)
    predictions.to_csv(output / 'backtest_predictions.csv', index=False)
    metrics = score(predictions)
    metrics.to_csv(output / 'candidate_metrics.csv', index=False)
    development = metrics[(metrics['period'] == 'development_2025') & metrics.offset.isin([2, 3]) & ~metrics.model.str.startswith('diagnostic_')]
    chosen = development.groupby('model').mae.mean().idxmin()
    news_chosen = development[development.model.str.startswith('news_')].groupby('model').mae.mean().idxmin()
    comparisons = []
    for label in ('news_pls_5y', 'news_ridge_5y'):
        for offsets, band in [((2, 3), 'next_two_blocks'), ((4, 5, 6), 'second_month'), ((7, 8, 9), 'third_month')]:
            result = bootstrap_gain(predictions[predictions.model.eq(label)],
                                    predictions[predictions.model.eq('baseline_pls_5y')], offsets=offsets)
            result.update(model=label, band=band)
            comparisons.append(result)
    evidence = pd.DataFrame(comparisons)
    evidence.to_csv(output / 'news_incremental_evidence.csv', index=False)
    benchmark_evidence = []
    for benchmark in ('diagnostic_own_history', 'diagnostic_last_price'):
        for offsets, band in [((2, 3), 'next_two_blocks'), ((4, 5, 6), 'second_month'), ((7, 8, 9), 'third_month')]:
            result = bootstrap_gain(predictions[predictions.model.eq(news_chosen)],
                predictions[predictions.model.eq(benchmark)], offsets=offsets)
            benchmark_evidence.append(dict(benchmark=benchmark, band=band, **result))
    pd.DataFrame(benchmark_evidence).to_csv(output / 'benchmark_evidence.csv', index=False)
    selected_forecast = predictions[(predictions['asof'] == rows['asof'].max()) & predictions.model.eq(chosen)]
    news_forecast = predictions[(predictions['asof'] == rows['asof'].max()) & predictions.model.eq(news_chosen)]
    selected_forecast.to_csv(output / 'experimental_selected_forecast.csv', index=False)
    news_forecast.to_csv(output / 'experimental_news_forecast.csv', index=False)
    # Current attribution is relative to the fitted training-mean reference, not causality.
    news_kind = 'pls_robust' if news_chosen == 'news_pls_5y' else 'ridge_robust'
    _, fitted, _ = fit_predict(news_kind, 5, rows, augmented, targets, rows.index[-1], all_columns)
    joblib.dump(fitted, output / 'news_copper_joint_model.joblib')
    pipe = fitted.regressor_
    z = pipe[:-1].transform(augmented[[-1]])[0]
    coefficients = np.asarray(pipe.named_steps['model'].coef_)
    if coefficients.shape == (len(z), 9):
        coefficients = coefficients.T
    coefficients = coefficients * fitted.transformer_.scale_[:, None]
    reference = fitted.transformer_.inverse_transform(pipe.named_steps['model'].predict(np.zeros((1, len(z)))))[0]
    effects = coefficients * z
    if not np.allclose(reference + effects.sum(axis=1), fitted.predict(augmented[[-1]])[0], atol=1e-6):
        raise RuntimeError('Attribution does not reconstruct forecast')
    retained = dictionary.loc[pipe.named_steps['coverage'].keep_].reset_index(drop=True)
    contributions = []
    for offset in range(9):
        base_price = rows.origin_price.iloc[-1] * np.exp(reference[offset] / 100)
        effect = effects[offset].sum()
        multiplier = base_price * np.expm1(effect / 100) / effect if abs(effect) > 1e-10 else base_price / 100
        if offset == 0:
            item = rows.iloc[-1]
            multiplier *= item.estimated_remaining_weekdays / (item.observed_current_block_days + item.estimated_remaining_weekdays)
        for j, item in retained.iterrows():
            contributions.append(dict(**item.to_dict(), offset=offset+1,
                contribution_usd=effects[offset, j] * multiplier,
                coefficient_return_pct_per_std=coefficients[offset, j], standardized_input=z[j]))
    pd.DataFrame(contributions).to_csv(output / 'current_feature_contributions.csv', index=False)
    ablation_predictions, ablation_evidence = [], []
    for removed in ('mining_com', 'chile_local', 'peru_local', 'financial_tone'):
        if removed == 'financial_tone':
            columns = np.r_[base_columns, X.shape[1] + np.flatnonzero(~news.columns.str.endswith('_tone_net'))]
            changed = augmented
        else:
            # Also rebuild the cross-source copper group, so removed headlines cannot leak back in.
            subset = frame[~frame.channel.eq(removed)]
            rebuilt = pd.DataFrame([window_features(subset, date) for date in rows['asof']], columns=news.columns)
            changed = np.column_stack([X, rebuilt.to_numpy(float)])
            columns = all_columns
        variant = []
        for index in rows.index[rows['asof'] >= '2025-01-01']:
            prices, _, count = fit_predict(news_kind, 5, rows, changed, targets, index, columns)
            variant.extend(prediction_rows(prices, rows.iloc[index], targets[index], 'without_' + removed, count))
        variant = pd.DataFrame(variant)
        ablation_predictions.append(variant)
        for offsets, band in [((2, 3), 'next_two_blocks'), ((4, 5, 6), 'second_month'), ((7, 8, 9), 'third_month')]:
            result = bootstrap_gain(predictions[predictions.model.eq(news_chosen)], variant, offsets=offsets)
            ablation_evidence.append(dict(removed=removed, band=band, **result))
        print('ABLATION', removed, flush=True)
    pd.concat(ablation_predictions, ignore_index=True).to_csv(output / 'source_ablation_predictions.csv', index=False)
    pd.DataFrame(ablation_evidence).to_csv(output / 'source_ablation_evidence.csv', index=False)
    manifest = dict(status='EXPERIMENTAL_NOT_PRODUCTION', generated_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),
        decision_date=str(decision.date()), price_asof=str(last_price.date()),
        historical_price_reporting_delay_days=delay, headline_records=len(frame),
        first_headline=str(frame.published_at.min()), last_headline=str(frame.published_at.max()),
        base_predictors=X.shape[1], news_predictors=news.shape[1],
        selected_on_2025=chosen, best_news_candidate_on_2025=news_chosen,
        source_counts=frame.channel.value_counts().to_dict(),
        archive_sha256=hashlib.sha256((archive / 'headlines.csv').read_bytes()).hexdigest(),
        experiment_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        validation='Purged chronological labels; 2025 model selection; 2026 test; news availability publication day + one UTC day',
        production_changed=False, airflow_changed=False,
        limitations=['Incomplete archive and changing source coverage; counts mean observed sample only',
          'Original publication times and revisions not independently verified',
          'Sentiment is general financial tone, not copper price sentiment',
          'Spanish model uses machine-translated financial sentences, not validated local annotations',
          'Correlation/FDR nominal p-values do not account fully for time-series dependence',
          'Model comparisons are exploratory; previous model development used this period',
          'First block includes observed days and nowcasts unreported days; weekday weights omit verified LME holidays'])
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2), flush=True)
    print(selected_forecast[['model', 'period_start', 'period_end', 'prediction']].to_string(index=False), flush=True)
    print(evidence.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
