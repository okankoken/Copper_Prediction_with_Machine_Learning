"""Experimental three-block monthly forecasting with joint multivariate models.

No production writes. Day 1-10, 11-20, 21-month-end averages are independent
targets, never interpolated from a monthly point. The latest daily observation
determines the within-block forecast phase used at every historical origin.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.paths import CONFIG_DIR, DIAGNOSTICS_DIR, MARKET_RAW_DIR, MONTHLY_DIR, PREDICTIONS_DIR

FAMILIES = {
    "copper_market": "metals", "other_metals": "metals", "commodities": "metals",
    "equities_companies": "equities", "equities_indices": "equities",
    "china": "china", "global_macro": "macro", "macro_fred": "macro", "leading_indicators": "macro",
    "shipping": "shipping", "risk": "risk", "turkey": "turkey", "peru_cost_drivers": "peru_costs",
}


def block_id(date):
    date = pd.Timestamp(date)
    return date.year * 36 + (date.month - 1) * 3 + min((date.day - 1) // 10, 2)


def block_dates(identifier):
    year, remainder = divmod(int(identifier), 36)
    month, block = divmod(remainder, 3)
    start = pd.Timestamp(year=year, month=month + 1, day=block * 10 + 1)
    end = start.replace(day=(block + 1) * 10) if block < 2 else start + pd.offsets.MonthEnd(0)
    return start, end


def partial_block_mean(observed_sum, observed_count, remaining_prediction, estimated_remaining_days):
    return (observed_sum + remaining_prediction * estimated_remaining_days) / (observed_count + estimated_remaining_days)


class CoverageImputer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.keep_ = (np.isfinite(X).mean(axis=0) >= .6) & (np.nanstd(X, axis=0) > 1e-10)
        if not self.keep_.any():
            raise ValueError("No predictors with sufficient training coverage")
        self.means_ = np.nanmean(X[:, self.keep_], axis=0)
        return self

    def transform(self, X):
        result = np.asarray(X, float)[:, self.keep_]
        return np.where(np.isfinite(result), result, self.means_)


class TrainingWinsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, enabled=True):
        self.enabled = enabled

    def fit(self, X, y=None):
        self.lower_ = np.quantile(X, .01, axis=0)
        self.upper_ = np.quantile(X, .99, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_) if self.enabled else np.asarray(X)


def make_estimator(kind):
    regressor = PLSRegression(n_components=4, scale=False, max_iter=200, tol=1e-6) if kind == "pls_robust" else Ridge(alpha=100., solver="cholesky")
    pipeline = Pipeline([("coverage", CoverageImputer()),
                         ("winsor", TrainingWinsorizer(enabled=kind != "ridge_raw")),
                         ("scale", StandardScaler()), ("model", regressor)])
    return TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())


def monthly_bank(master, plan, last_month):
    index = pd.period_range(master.date.min().to_period("M"), last_month, freq="M")
    source = master.set_index(master.date.dt.to_period("M")).reindex(index)
    arrays, metadata, audit = [], [], []
    for _, item in plan[plan["include"].astype(str).str.lower().eq("true")].drop_duplicates("output_column").iterrows():
        column = item.output_column
        status = "INCLUDED"
        if column == "cash_settlement_usd_per_ton":
            status = "OWN_HISTORY_BASELINE"
        elif item.frequency == "annual":
            status = "QUARANTINED_RELEASE_TIME_UNVERIFIED"
        elif column not in source:
            status = "MISSING_SOURCE"
        audit.append({"source": column, "category": item.category, "status": status})
        if status != "INCLUDED":
            continue
        values = pd.to_numeric(source[column], errors="coerce")
        lags = (1, 3, 6, 12) if item.availability_rule == "same_month" else (2, 3, 6, 12)
        for difference in (1, 12):
            for lag in lags:
                arrays.append(values.diff(difference).shift(lag).to_numpy())
                metadata.append({"feature": f"{column}:diff{difference}:lag{lag}", "source": column,
                                 "family": FAMILIES.get(item.category, item.category), "lag_months": lag,
                                 "transform": f"difference_{difference}m"})
    return index, np.column_stack(arrays), pd.DataFrame(metadata), pd.DataFrame(audit)


def build_dataset(daily, master, plan, decision_date=None, price_delay_days=0, allow_empty_block=False):
    daily = daily.sort_values("date").drop_duplicates("date").set_index("date")
    daily = daily[daily.cash_settlement_usd_per_ton.notna()]
    last = daily.index.max()
    decision_date = pd.Timestamp(decision_date) if decision_date is not None else last
    if decision_date < last or price_delay_days < 0:
        raise ValueError('Decision date cannot precede last price; reporting delay must be nonnegative')
    current_block = block_id(decision_date)
    start, _ = block_dates(current_block)
    phase = (decision_date - start).days
    price = daily.cash_settlement_usd_per_ton
    own = pd.DataFrame(index=daily.index)
    for lag in (1, 5, 10, 20, 60):
        own[f"copper_log_return_{lag}trading_days"] = np.log(price / price.shift(lag)) * 100
    for window in (20, 60):
        own[f"copper_volatility_{window}days"] = np.log(price).diff().rolling(window).std() * 100
    own["cash_3month_spread_pct"] = (price / daily.copper_3_month_usd_per_ton - 1) * 100
    for lag in (5, 20):
        own[f"copper_stock_change_{lag}days"] = daily.copper_stock_ton.pct_change(lag, fill_method=None) * 100
    identifiers = [block_id(date) for date in daily.index]
    blocks = daily.assign(block=identifiers).groupby("block").cash_settlement_usd_per_ton.agg(["mean", "count"])
    periods, bank, metadata, audit = monthly_bank(master, plan, decision_date.to_period("M"))
    rows, Xrows, Yrows = [], [], []
    for identifier in range(block_id(master.date.min()), current_block + 1):
        beginning, end = block_dates(identifier)
        asof = min(beginning + pd.Timedelta(days=phase), end)
        if asof > decision_date:
            continue
        known = daily.loc[:asof - pd.Timedelta(days=price_delay_days)]
        if not len(known):
            continue
        observed = known.loc[beginning:, "cash_settlement_usd_per_ton"]
        if not len(observed) and not allow_empty_block:
            continue
        latest = known.iloc[-1]
        own_values = own.loc[known.index[-1]].to_numpy(float)
        remaining_days = int(np.busday_count((known.index[-1] + pd.Timedelta(days=1)).date(), (end + pd.Timedelta(days=1)).date()))
        calendar = [np.log(observed.mean() / latest.cash_settlement_usd_per_ton) * 100,
                    float(len(observed)), float(remaining_days), float(identifier % 3),
                    np.sin(2 * np.pi * asof.month / 12), np.cos(2 * np.pi * asof.month / 12)]
        monthly_row = bank[periods.get_loc(asof.to_period("M"))]
        Xrows.append(np.concatenate([own_values, calendar, monthly_row]))
        targets = []
        for offset in range(9):
            _, target_end = block_dates(identifier + offset)
            targets.append(float(blocks.loc[identifier + offset, "mean"])
                           if target_end <= last and identifier + offset in blocks.index
                           and blocks.loc[identifier + offset, "count"] >= 3 else np.nan)
        full_block_actual = targets[0]
        remaining_actual = daily.loc[(daily.index > known.index[-1]) & (daily.index <= end), "cash_settlement_usd_per_ton"]
        targets[0] = (float(remaining_actual.mean()) if len(remaining_actual) else float(observed.mean())) if end <= last else np.nan
        Yrows.append(targets)
        rows.append({"block": identifier, "asof": asof, "last_observation": known.index[-1],
                     "origin_price": latest.cash_settlement_usd_per_ton,
                     "last_label_end": block_dates(identifier + 8)[1], "observed_current_block_days": len(observed),
                     "observed_current_block_sum": observed.sum(), "estimated_remaining_weekdays": remaining_days,
                     "current_block_actual_mean": full_block_actual})
    own_names = list(own.columns) + ["observed_block_mean_vs_last_price", "observed_block_days", "estimated_remaining_weekdays", "block_within_month", "month_sin", "month_cos"]
    own_metadata = pd.DataFrame([{"feature": name, "source": "copper_daily_history", "family": "own_history", "lag_months": 0,
                                  "transform": name} for name in own_names])
    metadata = pd.concat([own_metadata, metadata], ignore_index=True)
    X = np.asarray(Xrows, float)
    X[~np.isfinite(X)] = np.nan
    return pd.DataFrame(rows), X, np.asarray(Yrows), metadata, audit, blocks, phase


def training_indices(rows, targets, asof, years):
    return np.flatnonzero((rows["asof"] < asof) & (rows["asof"] >= asof - pd.DateOffset(years=years))
                          & (rows.last_label_end <= asof) & np.isfinite(targets).all(axis=1))


def fit_predict(kind, years, rows, X, targets, index, columns):
    asof = rows["asof"].iloc[index]
    training = training_indices(rows, targets, asof, years)
    if len(training) < 48:
        raise ValueError(f"Insufficient training {asof}/{years}y: {len(training)}")
    y = np.log(targets[training] / rows.origin_price.to_numpy()[training, None]) * 100
    model = make_estimator(kind)
    model.fit(X[training][:, columns], y)
    returns = model.predict(X[[index]][:, columns])[0]
    prices = rows.origin_price.iloc[index] * np.exp(returns / 100)
    item = rows.iloc[index]
    prices[0] = partial_block_mean(item.observed_current_block_sum, item.observed_current_block_days,
                                  prices[0], item.estimated_remaining_weekdays)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Nonfinite or nonpositive model output")
    return prices, model, len(training)


def prediction_rows(prices, item, targets, label, training_rows):
    rows = []
    for offset, prediction in enumerate(prices):
        start, end = block_dates(item.block + offset)
        rows.append({"model": label, "asof": item["asof"], "last_observation": item.last_observation,
                     "origin_price": item.origin_price, "offset": offset + 1,
                     "period_start": start, "period_end": end, "prediction": float(prediction),
                     "actual": item.current_block_actual_mean if offset == 0 else targets[offset], "training_rows": training_rows,
                     "partly_observed_target": offset == 0})
    return rows


def score(predictions):
    rows = []
    for (model, offset), group in predictions[predictions.actual.notna()].groupby(["model", "offset"]):
        for period, mask in (("development_2025", group.period_end < "2026-01-01"),
                             ("validation_2026", group.period_end >= "2026-01-01")):
            current = group[mask]
            if not len(current):
                continue
            error = current.prediction - current.actual
            rows.append({"model": model, "offset": int(offset), "period": period,
                         "observations": len(current), "mape_pct": float((error.abs() / current.actual).mean() * 100),
                         "mae": float(error.abs().mean()), "bias": float(error.mean())})
    return pd.DataFrame(rows)


def bootstrap_gain(full, other, offsets=(2, 3)):
    keys = ["asof", "offset"]
    data = full.merge(other, on=keys, suffixes=("_full", "_other"))
    data = data[data.actual_full.notna() & (data.period_end_full >= "2026-01-01") & data.offset.isin(offsets)].copy()
    data["gain"] = ((data.prediction_other - data.actual_full).abs() - (data.prediction_full - data.actual_full).abs())
    monthly = data.groupby(data["asof"].dt.to_period("M")).gain.mean()
    values = monthly.to_numpy()
    if not len(values):
        return {"monthly_blocks": 0, "mean_gain_usd": np.nan, "bootstrap_low": np.nan, "bootstrap_high": np.nan}
    rng = np.random.default_rng(0)
    distribution = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    return {"monthly_blocks": len(values), "mean_gain_usd": float(values.mean()),
            "bootstrap_low": float(np.quantile(distribution, .025)), "bootstrap_high": float(np.quantile(distribution, .975))}


def historical_audit(daily, forecast):
    monthly = daily.set_index("date").cash_settlement_usd_per_ton.resample("ME").mean()
    completed = pd.Timestamp(forecast.forecast_origin.iloc[0])
    monthly = monthly.loc[:completed]
    rows = []
    for _, item in forecast.iterrows():
        h = int(item.horizon)
        for name, base in (("daily_history_2008_onward", monthly), ("model_history_2015_onward", monthly.loc["2015-01-01":])):
            cumulative = (base.shift(-h) / base - 1).dropna() * 100
            mom = base.pct_change().dropna() * 100
            for measure, sample, predicted in (("cumulative_vs_origin", cumulative, item.change_pct_from_origin),
                                                ("month_to_month", mom, item.month_over_month_change_pct)):
                count = int((sample >= predicted).sum()) if predicted >= 0 else int((sample <= predicted).sum())
                rows.append({"horizon": h, "forecast_date": item.forecast_date, "history": name, "measure": measure,
                             "predicted_change_pct": predicted, "historical_observations": len(sample),
                             "same_direction_at_least_as_large_count": count,
                             "historical_frequency_pct": count / len(sample) * 100,
                             "q01": sample.quantile(.01), "q05": sample.quantile(.05),
                             "q95": sample.quantile(.95), "q99": sample.quantile(.99),
                             "historical_min": sample.min(), "historical_max": sample.max()})
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    output = DIAGNOSTICS_DIR / "ten_day_joint_pilot"
    output.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(MARKET_RAW_DIR / "lme_copper_daily.csv", parse_dates=["date"])
    master = pd.read_csv(MONTHLY_DIR / "copper_monthly_master.csv", parse_dates=["date"])
    plan = pd.read_csv(CONFIG_DIR / "master_feature_plan.csv")
    rows, X, targets, metadata, audit, blocks, phase = build_dataset(daily, master, plan)
    metadata.to_csv(output / "feature_dictionary.csv", index=False)
    audit.to_csv(output / "source_audit.csv", index=False)
    rows.to_csv(output / "origin_calendar.csv", index=False)
    pd.DataFrame(targets).to_csv(output / "training_targets_remaining_then_blocks.csv", index=False)
    active = pd.read_csv(PREDICTIONS_DIR / "copper_production_forecast_latest.csv")
    historical_audit(daily, active).to_csv(output / "historical_move_audit.csv", index=False)
    columns = np.arange(X.shape[1])
    own_columns = np.flatnonzero(metadata.family.eq("own_history"))
    origins = rows.index[rows["asof"] >= "2025-01-01"].tolist()
    configs = [(kind, years) for kind in ("ridge_raw", "ridge_robust", "pls_robust") for years in (5, 8, 10)]
    predictions, latest_models = [], {}
    for kind, years in configs:
        label = f"{kind}_{years}y"
        for index in origins:
            prices, fitted, count = fit_predict(kind, years, rows, X, targets, index, columns)
            predictions.extend(prediction_rows(prices, rows.iloc[index], targets[index], label, count))
            if index == rows.index[-1]:
                latest_models[label] = fitted
        print(f"COMPARED {label}", flush=True)
    for index in origins:
        prices, _, count = fit_predict("ridge_robust", 5, rows, X, targets, index, own_columns)
        predictions.extend(prediction_rows(prices, rows.iloc[index], targets[index], "own_history_only_5y", count))
        naive = np.repeat(rows.origin_price.iloc[index], 9)
        item = rows.iloc[index]
        naive[0] = partial_block_mean(item.observed_current_block_sum, item.observed_current_block_days,
                                      naive[0], item.estimated_remaining_weekdays)
        predictions.extend(prediction_rows(naive, item, targets[index], "last_price_benchmark", 0))
    predictions = pd.DataFrame(predictions)
    predictions.to_csv(output / "candidate_predictions.csv", index=False)
    metrics = score(predictions)
    metrics.to_csv(output / "candidate_metrics.csv", index=False)
    # Model choice uses only 2025 realized future blocks, not the current partial block.
    dev = predictions[(predictions.period_end < "2026-01-01") & predictions.offset.isin([2, 3]) & predictions.actual.notna()]
    dev = dev[~dev.model.isin(["own_history_only_5y", "last_price_benchmark"])]
    ranking = dev.groupby("model").apply(lambda g: ((g.prediction - g.actual).abs() / g.actual).mean(), include_groups=False).sort_values()
    chosen = str(ranking.index[0])
    kind, years_tag = chosen.rsplit("_", 1)
    years = int(years_tag[:-1])
    latest = predictions[(predictions.model == chosen) & (predictions["asof"] == rows["asof"].max())].copy()
    latest.to_csv(output / "experimental_ten_day_forecast.csv", index=False)
    full = predictions[predictions.model == chosen]
    evaluations = []
    for benchmark in ("own_history_only_5y", "last_price_benchmark"):
        evaluations.append({"comparison": f"{benchmark} minus {chosen}", **bootstrap_gain(full, predictions[predictions.model == benchmark])})
    ablation_rows = []
    validation_origins = [i for i in origins if rows["asof"].iloc[i] >= pd.Timestamp("2026-01-01")]
    for family in sorted(set(metadata.family) - {"own_history"}):
        for mode in ("without", "only"):
            keep = metadata.family.ne(family) if mode == "without" else metadata.family.isin(["own_history", family])
            variant = f"{mode}_{family}"
            selected_columns = np.flatnonzero(keep)
            subset_rows = []
            for index in validation_origins:
                prices, _, count = fit_predict(kind, years, rows, X, targets, index, selected_columns)
                subset_rows.extend(prediction_rows(prices, rows.iloc[index], targets[index], variant, count))
            subset = pd.DataFrame(subset_rows)
            ablation_rows.extend(subset_rows)
            evidence = bootstrap_gain(full, subset)
            evaluations.append({"comparison": f"{variant} minus full", "family": family, "mode": mode, **evidence})
        print(f"TESTED FAMILY {family}", flush=True)
    pd.DataFrame(ablation_rows).to_csv(output / "group_ablation_predictions.csv", index=False)
    evidence = pd.DataFrame(evaluations)
    evidence["interpretation"] = np.where(evidence.bootstrap_low > 0, "POSITIVE_CONDITIONAL_OUTER_GAIN",
                                         np.where(evidence.bootstrap_high < 0, "NEGATIVE_CONDITIONAL_OUTER_GAIN", "UNCERTAIN_GAIN"))
    evidence.to_csv(output / "group_evidence.csv", index=False)
    # Current joint-model attribution: all retained inputs contribute together.
    fitted = latest_models[chosen]
    pipe = fitted.regressor_
    z = pipe[:-1].transform(X[[-1]])[0]
    mask = pipe.named_steps["coverage"].keep_
    coef = np.asarray(pipe.named_steps["model"].coef_)
    if coef.shape == (len(z), 9):
        coef = coef.T
    coef = coef * fitted.transformer_.scale_[:, None]
    baseline = fitted.transformer_.inverse_transform(pipe.named_steps["model"].predict(np.zeros((1, len(z)))))[0]
    log_effects = coef * z
    reconstructed = baseline + log_effects.sum(axis=1)
    predicted_return = fitted.predict(X[[-1]])[0]
    if not np.allclose(reconstructed, predicted_return, atol=1e-6):
        raise RuntimeError("Current joint-model contribution mismatch")
    retained = metadata.loc[mask].reset_index(drop=True)
    attribution_rows = []
    for offset in range(9):
        base_price = rows.origin_price.iloc[-1] * np.exp(baseline[offset] / 100)
        total_effect = log_effects[offset].sum()
        multiplier = base_price * np.expm1(total_effect / 100) / total_effect if abs(total_effect) > 1e-10 else base_price / 100
        if offset == 0:
            item = rows.iloc[-1]
            multiplier *= item.estimated_remaining_weekdays / (item.observed_current_block_days + item.estimated_remaining_weekdays)
        for j, item in retained.iterrows():
            attribution_rows.append({**item.to_dict(), "offset": offset + 1,
                                     "coefficient_log_return_pct_per_std": coef[offset, j],
                                     "input_zscore_after_training_transform": z[j],
                                     "contribution_usd": log_effects[offset, j] * multiplier})
    pd.DataFrame(attribution_rows).to_csv(output / "joint_current_feature_contributions.csv", index=False)
    report = {"status": "EXPERIMENTAL_NOT_PRODUCTION", "asof": str(rows["asof"].max().date()),
              "within_block_calendar_day": phase + 1, "source_count_included": int(audit.status.eq("INCLUDED").sum()),
              "candidate_predictors": X.shape[1], "retained_predictors_in_chosen_current_model": int(mask.sum()),
              "selected_model_on_2025": chosen, "targets": "remaining days in current block then next 8 block means; observed days fixed",
              "periods": "1-10, 11-20, 21-month-end; non-trading days excluded from observed means",
              "current_first_target": "partial nowcast; some trading-day prices already observed",
              "joint_models": "multivariate ridge and supervised multi-output PLS; all admitted sources combined without univariate correlation selection",
              "robust_variant": "input winsorization at training-only 1st/99th percentiles; no output price clipping",
              "validation": "chronological historical origins; all nine training labels matured by each origin; choice on 2025; evaluation on 2026",
              "bootstrap": "2000 month-cluster resamples; small, overlapping time-series evidence is not definitive causality",
              "publication_assumptions": "market monthly series previous completed month or older; other monthly series assumed two-month lag or older; annual series quarantined",
              "limitations": "current-vintage data; nominal windows can have shorter effective histories; remaining-day weights use weekdays, not verified historical LME holidays; no guarantee of improvement; not published",
              "forecast_changed": False, "airflow_changed": False}
    (output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(latest[["offset", "period_start", "period_end", "prediction", "partly_observed_target"]].to_string(index=False), flush=True)
    print(evidence.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
