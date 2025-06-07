import os
import sys
import pytest
try:
    import pandas as pd
except ModuleNotFoundError:
    pytest.skip("pandas not installed", allow_module_level=True)

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data import compute_features


def test_compute_features_basic():
    data = {
        "Open": list(range(1,61)),
        "Close": list(range(1,61)),
        "High": list(range(1,61)),
        "Low": list(range(1,61)),
        "Volume": [100 + i for i in range(60)],
    }
    df = pd.DataFrame(data, index=pd.date_range("2020-01-01", periods=60))

    feats = compute_features(df)
    assert "RSI14" in feats.columns
    assert "SMA5" in feats.columns
    assert "Open_Lag1" in feats.columns
    from utils import load_config
    cfg = load_config()
    vw = cfg["feature_engineering"]["vwap_window"]
    assert f"VWAP_{vw}" in feats.columns


def test_compute_features_missing_fundamentals():
    data = {
        "Open": list(range(1,61)),
        "Close": list(range(1,61)),
        "High": list(range(1,61)),
        "Low": list(range(1,61)),
        "Volume": [100 + i for i in range(60)],
        "TrailingPE": [float('nan')]*60,
        "ForwardPE": [float('nan')]*60,
        "PriceToBook": [float('nan')]*60,
        "TrailingEPS": [float('nan')]*60,
    }
    df = pd.DataFrame(data, index=pd.date_range("2020-01-01", periods=60))

    feats = compute_features(df)
    assert len(feats) == 60
    assert "TrailingPE" not in feats.columns

