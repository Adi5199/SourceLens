import os
import sys
import pytest

try:
    import pandas as pd
    import numpy as np
except ModuleNotFoundError:
    pytest.skip("pandas/numpy not installed", allow_module_level=True)

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import strategies
from utils import explain_performance


def build_df():
    idx = pd.date_range("2020-01-01", periods=30)
    data = {
        "Close": np.linspace(10, 20, 30),
        "High": np.linspace(10.5, 20.5, 30),
        "SMA20": np.linspace(10, 20, 30),
        "SMA50": np.linspace(9, 19, 30),
        "BB_Lower": np.linspace(9, 19, 30),
        "BB_Width": np.linspace(0.1, 0.5, 30),
        "RSI14": np.linspace(25, 75, 30),
        "Momentum_5": np.arange(30),
    }
    return pd.DataFrame(data, index=idx)


def test_strategy_functions_return_series():
    df = build_df()
    for func in [strategies.trend_following, strategies.mean_reversion,
                 strategies.momentum, strategies.volatility_breakout]:
        sig = func(df)
        assert isinstance(sig, pd.Series)
        assert len(sig) == len(df)


def test_explain_performance_text():
    text = explain_performance({"Sharpe": 1.2, "Max Drawdown": 0.1, "Total Return": 0.2})
    assert isinstance(text, str)
    assert text
