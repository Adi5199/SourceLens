# Stock Prediction Utilities

This repository contains a PyQt-based UI and TensorFlow models for experimental
stock price forecasting. Data is pulled with `yfinance`, features are generated
with the `ta` library and models are trained to predict future open and close
prices. Everything here is for research only—use at your own risk.

## Setup

Requires **Python 3.10+**. Install dependencies and run the application:

```bash
pip install -r requirements.txt
python main.py
```

When fetching data you can tick **Include Market Data** to add a reference
index as additional features. The symbol used comes from
`market.index_symbol` in `config.yaml`, so you can switch between the Nifty
50 (``^NSEI``) or S&P 500 (``^GSPC``) depending on your market.

Unit tests can be executed with **pytest**:

```bash
pytest
```

The color palette used by the UI can be customised via `config.yaml` under
`plotting.theme`. Button background colours correspond to the keys
`button_fetch_bg`, `button_train_bg`, `button_test_bg` and `button_reset_bg`.

## Engineered Features

`data.py:compute_features` enriches raw OHLCV data with a variety of technical
indicators. Along with moving averages, Bollinger Bands, RSI, MACD and other
existing metrics, the following features based on the **Open** column are
generated. Recent updates also add more time‑series attributes:

- `Open_Lag1` – previous day's open price.
- `Open_Pct_Change` – percentage change in the open price.
- `Open_Close_Diff` – difference between open and close prices for the day.
- `High_Low_Pct` – intraday high/low range relative to close.
- `Open_Close_Pct` – open/close percentage move.
- `Volatility_5` – rolling 5‑day standard deviation of returns.
- `Volume_MA5` – 5‑day moving average of volume.
- `DOW_Sin`/`DOW_Cos` – cyclical encoding of day of week.
- `Market_Returns`/`Market_Close_Lag1` – market index features when the
  *Include Market Data* option is enabled.

## Improving Prediction Accuracy

The project intentionally keeps the training loop simple. Recent updates add
optional walk‑forward cross‑validation, a lightweight random search over the
learning rate and richer feature engineering. An ensemble of models can also be
trained for more robust forecasts. When enabled via the configuration, these
steps typically yield lower error rates compared to a single hold‑out split.

The GUI now features a modern dark theme inspired by uiverse.io snippets. When
`style.qss` is present in the working directory it will be loaded automatically.
During model training, progress updates are shown for each cross‑validation fold
and hyperparameter trial so long operations no longer appear frozen.
