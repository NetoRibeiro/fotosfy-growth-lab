"""Forecasting helpers: feature frames, rolling-origin backtests and error metrics.

The backtest uses Nixtla's statsforecast (statistical models) and mlforecast (LightGBM) with
conformal prediction intervals. This module only wires them together and scores the result,
so the notebook can stay focused on the decisions.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .simulator import SimulationResult

CALENDAR_FEATURES = ["dow", "doy_sin", "doy_cos"]


def forecast_frame(
    sim: SimulationResult, target: str = "installs", spend_halflives: tuple[int, ...] = (3, 14)
) -> pd.DataFrame:
    """National daily series in Nixtla's long format, plus spend-plan and calendar features.

    Spend enters as exponentially weighted means at a few half-lives: a generic way to let the
    model learn carryover without assuming the (in reality unknown) true adstock decay.
    These features use spend up to day t only, which in planning is known ahead (the budget plan).
    """
    nat = sim.national()
    df = pd.DataFrame({"unique_id": target, "ds": nat.index, "y": nat[target].to_numpy(float)})
    for ch in sim.channel_names:
        spend = nat[f"spend_{ch}"]
        for hl in spend_halflives:
            df[f"{ch}_ewm{hl}"] = spend.ewm(halflife=hl).mean().to_numpy()
    doy = df["ds"].dt.day_of_year
    df["dow"] = df["ds"].dt.day_of_week
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df.reset_index(drop=True)


def spend_features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if "_ewm" in c]


# ---------------------------------------------------------------- metrics


def wape(y, yhat) -> float:
    """Weighted absolute percentage error: sum |error| / sum |actual|."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / np.abs(y).sum())


def mase(y, yhat, y_train, season: int = 7) -> float:
    """MAE scaled by the in-sample MAE of the seasonal naive forecast. Below 1 beats it."""
    y, yhat, y_train = (np.asarray(a, float) for a in (y, yhat, y_train))
    scale = np.mean(np.abs(y_train[season:] - y_train[:-season]))
    return float(np.mean(np.abs(y - yhat)) / scale)


def coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


# ---------------------------------------------------------------- backtest


def run_backtest(
    df: pd.DataFrame,
    h: int = 56,
    n_windows: int = 6,
    level: int = 80,
    calibration_windows: int = 4,
    stats_models: tuple[str, ...] = ("SeasonalNaive", "AutoETS", "AutoARIMA"),
    lgbm_variants: dict[str, list[str]] | None = None,
    season: int = 7,
) -> pd.DataFrame:
    """Rolling-origin cross-validation: n_windows forecasts of h days, origins h days apart.

    Each model is refit at every origin on all data before it (expanding window).
    Prediction intervals are conformal: calibrated on the model's own errors in
    `calibration_windows` earlier windows, so they assume no distributional form.

    lgbm_variants maps a model name to its exogenous columns, e.g.
    {"LGBM+spend": spend + calendar, "LGBM": calendar}. Default: both.
    Returns one row per (cutoff, ds) with y and every model's point forecast and interval.
    """
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive
    from statsforecast.utils import ConformalIntervals

    if lgbm_variants is None:
        lgbm_variants = {
            "LGBM+spend": spend_features(df) + CALENDAR_FEATURES,
            "LGBM": CALENDAR_FEATURES,
        }

    factories = {
        "SeasonalNaive": lambda: SeasonalNaive(season_length=season),
        "AutoETS": lambda: AutoETS(season_length=season),
        "AutoARIMA": lambda: AutoARIMA(season_length=season),
    }
    cv_kwargs = dict(h=h, n_windows=n_windows, step_size=h, level=[level])
    base = df[["unique_id", "ds", "y"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = None
        if stats_models:
            sf = StatsForecast(models=[factories[m]() for m in stats_models], freq="D", n_jobs=1)
            cv = sf.cross_validation(
                df=base,
                prediction_intervals=ConformalIntervals(h=h, n_windows=calibration_windows),
                **cv_kwargs,
            )
        for name, cols in lgbm_variants.items():
            part = _lgbm_cv(df, name, cols, calibration_windows, cv_kwargs)
            cv = part if cv is None else cv.merge(part.drop(columns="y"), on=["unique_id", "ds", "cutoff"])
    return cv.reset_index(drop=True)


def _lgbm_cv(df, name, cols, calibration_windows, cv_kwargs):
    import lightgbm as lgb
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean
    from mlforecast.target_transforms import Differences
    from mlforecast.utils import PredictionIntervals

    model = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10,
        random_state=0, verbose=-1,
    )
    # Week-over-week differencing removes level and trend, which trees cannot extrapolate.
    mlf = MLForecast(
        models={name: model},
        freq="D",
        lags=[7, 14, 28],
        lag_transforms={7: [RollingMean(7), RollingMean(28)]},
        target_transforms=[Differences([7])],
    )
    return mlf.cross_validation(
        df=df[["unique_id", "ds", "y", *cols]],
        static_features=[],
        prediction_intervals=PredictionIntervals(n_windows=calibration_windows, h=cv_kwargs["h"]),
        **cv_kwargs,
    )


def model_names(cv: pd.DataFrame) -> list[str]:
    fixed = {"unique_id", "ds", "cutoff", "y"}
    return [c for c in cv.columns if c not in fixed and "-lo-" not in c and "-hi-" not in c]


def score_backtest(cv: pd.DataFrame, df: pd.DataFrame, level: int = 80, season: int = 7) -> pd.DataFrame:
    """Per model and cutoff: WAPE, MASE (scaled on data before the cutoff) and interval coverage."""
    rows = []
    for cutoff, win in cv.groupby("cutoff"):
        y_train = df.loc[df["ds"] <= cutoff, "y"].to_numpy()
        for m in model_names(cv):
            rows.append({
                "model": m,
                "cutoff": cutoff,
                "WAPE": wape(win["y"], win[m]),
                "MASE": mase(win["y"], win[m], y_train, season),
                f"coverage_{level}": coverage(win["y"], win[f"{m}-lo-{level}"], win[f"{m}-hi-{level}"]),
            })
    return pd.DataFrame(rows)


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Average over cutoffs, plus how many cutoffs each model won on WAPE."""
    summary = scores.groupby("model").mean(numeric_only=True)
    wins = scores.loc[scores.groupby("cutoff")["WAPE"].idxmin(), "model"].value_counts()
    summary["windows won"] = wins.reindex(summary.index).fillna(0).astype(int)
    return summary.sort_values("WAPE")
