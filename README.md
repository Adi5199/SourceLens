# Stock Prediction Utilities

This repository contains a PyQt-based UI and TensorFlow models for experimental
stock price forecasting. Data is pulled with `yfinance`, features are generated
with the `ta` library and models are trained to predict future open and close
prices. Everything here is for research only—use at your own risk.

## Engineered Features

`data.py:compute_features` enriches raw OHLCV data with a variety of technical
indicators. Along with moving averages, Bollinger Bands, RSI, MACD and other
existing metrics, the following features based on the **Open** column are
generated:

- `Open_Lag1` – previous day's open price.
- `Open_Pct_Change` – percentage change in the open price.
- `Open_Close_Diff` – difference between open and close prices for the day.
