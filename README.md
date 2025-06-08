# Stock Prediction Utilities

This repository contains a PyQt-based UI and TensorFlow models for stock price forecasting. Data is pulled with `yfinance`, features are generated with the `ta` library and models are trained to predict future open and close
prices.

## Setup

Requires **Python 3.10+**. Install dependencies and run the application:

```bash
pip install -r requirements.txt
python main.py
```

Interactive candlestick charts are rendered with **Plotly** inside a
`QWebEngineView`. Ensure `PyQtWebEngine` is installed (it's included in
`requirements.txt`). Exported charts can be saved as HTML or images using the
optional `kaleido` package.

## Testing

Make sure dependencies are installed before running the tests:

```bash
pip install -r requirements.txt
pytest
```

If a library such as `pandas` is missing the tests will be skipped.



The color palette used by the UI can be customised via `config.yaml` under
`plotting.theme`. The sentiment fetcher reads its base URL from
`sentiment.api_url` in the configuration so you can point it to your preferred
service.

## UI Styling

Buttons now feature rounded corners and a subtle drop shadow for a modern look.
Hovering or pressing them adjusts the background colour. These styles come from
`style.qss` which is loaded automatically if present. You can tweak fonts,
colours or disable the shadow effect by editing this stylesheet.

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

## Indicators

The **Indicators** tab visualises several technical metrics. A row of check
boxes below the main options lets you choose which overlays to display. When
selected and the required columns exist:

- **Bollinger** plots `BB_Upper` and `BB_Lower` and shades the band.
- **MACD** adds a third chart row showing `MACD`, `MACD_Signal` and the
  histogram.
- **ADX** and **CCI** overlay the oscillator chart with RSI.

Indicators only draw when their data is available.

## Improving Prediction Accuracy

The project intentionally keeps the training loop simple. Recent updates add
optional walk‑forward cross‑validation, a lightweight random search over the
learning rate and richer feature engineering. An ensemble of models can also be
trained for more robust forecasts. When enabled via the configuration, these
steps typically yield lower error rates compared to a single hold‑out split. A
new **N‑BEATS** architecture can be selected in the UI for additional model
flexibility.

The **Train & Predict** panel now exposes checkboxes for cross‑validation and a
spin box for the number of hyperparameter tuning trials. A multi‑output model
can be chosen via the configuration to jointly predict open and close prices.
Setting `training.seed` ensures experiments are reproducible across runs.

The GUI now features a modern dark theme inspired by uiverse.io snippets. When
`style.qss` is present in the working directory it will be loaded automatically.
During model training, progress updates are shown for each cross‑validation fold
and hyperparameter trial, with additional updates emitted after every epoch so
long operations no longer appear frozen.

## Advanced Strategies

The application includes several example trading strategies located in
`strategies.py`:

- **Trend Following** – trades in the direction of the prevailing trend using
  moving averages and the model forecast.
- **Mean Reversion** – looks for bounces when prices are below the Bollinger
  band and RSI is oversold.
- **Momentum** – enters when momentum indicators and predictions agree.
- **Volatility Breakout** – seeks large moves after volatility expands.

Select a strategy in the GUI and press **Run Strategy** to backtest it. A short
summary of the results will appear in the status box.

## License

Released under the [MIT License](LICENSE).

