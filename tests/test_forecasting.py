import numpy as np
import pandas as pd
import pytest

from fotosfy_lab import SimulationConfig, simulate
from fotosfy_lab.forecasting import (
    CALENDAR_FEATURES,
    coverage,
    forecast_frame,
    mase,
    run_backtest,
    score_backtest,
    spend_features,
    summarize,
    wape,
)


def test_metrics_on_known_values():
    y = np.array([10.0, 20.0, 30.0])
    assert wape(y, y) == 0
    assert wape(y, y + 6) == pytest.approx(18 / 60)
    assert coverage(y, y - 1, y + 1) == 1
    assert coverage(y, y + 1, y + 2) == 0
    # A forecast as good as the seasonal naive's in-sample error has MASE 1.
    y_train = np.arange(1.0, 30.0)  # naive lag-7 error is always 7
    assert mase(y, y + 7, y_train, season=7) == pytest.approx(1.0)


@pytest.fixture(scope="module")
def frame():
    return forecast_frame(simulate(SimulationConfig(seed=3)))


def test_forecast_frame(frame):
    assert list(frame.columns[:3]) == ["unique_id", "ds", "y"]
    assert len(spend_features(frame)) == 5 * 2
    assert frame[CALENDAR_FEATURES + spend_features(frame)].notna().all().all()
    assert frame["ds"].is_monotonic_increasing


@pytest.fixture(scope="module")
def backtest(frame):
    cv = run_backtest(frame, h=28, n_windows=3, calibration_windows=2, stats_models=("SeasonalNaive",))
    return cv, score_backtest(cv, frame)


def test_backtest_shape(backtest):
    cv, scores = backtest
    assert cv["cutoff"].nunique() == 3
    assert cv.groupby("cutoff").size().eq(28).all()
    # Every forecast lies strictly after its cutoff: no leakage of the evaluation window.
    assert (cv["ds"] > cv["cutoff"]).all()
    assert set(scores["model"]) == {"SeasonalNaive", "LGBM+spend", "LGBM"}


def test_spend_plan_beats_seasonal_naive(backtest):
    summary = summarize(backtest[1])
    assert summary.loc["LGBM+spend", "WAPE"] < summary.loc["SeasonalNaive", "WAPE"]
    assert summary.loc["LGBM+spend", "MASE"] < 1.2
