import os
import sys
import pandas as pd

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


def test_compute_features_with_market_data():
    data = {
        "Open": list(range(1, 61)),
        "Close": list(range(1, 61)),
        "High": list(range(1, 61)),
        "Low": list(range(1, 61)),
        "Volume": [100 + i for i in range(60)],
        "Market_Close": list(range(100, 160)),
    }
    df = pd.DataFrame(data, index=pd.date_range("2020-01-01", periods=60))
    feats = compute_features(df)
    assert "Market_Returns" in feats.columns
    assert "Market_Close_Lag1" in feats.columns
