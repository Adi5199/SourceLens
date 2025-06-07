import pandas as pd
import numpy as np
import yfinance as yf
from ta.volatility import BollingerBands
from ta.momentum import RSIIndicator
from ta.trend import MACD, ADXIndicator, CCIIndicator
from ta.volume import OnBalanceVolumeIndicator
from PyQt5.QtCore import QThread, pyqtSignal
from pandas_datareader import data as pdr
from utils import load_config
from sentiment import fetch_sentiment

config = load_config()
MARKET_SYMBOL = config.get("market", {}).get("index_symbol", "^GSPC")

class FetchWorker(QThread):
    finished = pyqtSignal(pd.DataFrame)
    progress = pyqtSignal(int)
    error = pyqtSignal(str)

    def __init__(self, ticker, period, include_market=True):
        super().__init__()
        self.ticker = ticker
        self.period = period
        self.include_market = include_market

    def run(self):
        try:
            self.progress.emit(10)
            df = yf.download(self.ticker, period=self.period, progress=False)
            if df.empty:
                self.error.emit("No data fetched.")
                return
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            col = "Close" if "Close" in df.columns else df.columns[0]
            df.rename(columns={col: "Close"}, inplace=True)
            df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

            # Optionally include market index data
            market = None
            if self.include_market:
                try:
                    market = yf.download(MARKET_SYMBOL, period=self.period, progress=False)
                except Exception as e:
                    self.error.emit(f"Market data fetch failed: {e}")
                if market is not None and not market.empty:
                    if isinstance(market.columns, pd.MultiIndex):
                        market.columns = market.columns.get_level_values(0)
                    market_close = pd.to_numeric(market["Close"], errors="coerce")
                    df = df.join(market_close.rename("Market_Close"), how="left")

            # Fundamental data as constant columns
            try:
                ticker = yf.Ticker(self.ticker)
                info = ticker.info
                fundamentals = {
                    "TrailingPE": info.get("trailingPE"),
                    "ForwardPE": info.get("forwardPE"),
                    "PriceToBook": info.get("priceToBook"),
                    "TrailingEPS": info.get("trailingEps"),
                }
                for k, v in fundamentals.items():
                    df[k] = float(v) if v is not None else np.nan
            except Exception as e:
                self.error.emit(f"Fundamental fetch failed: {e}")

            # Macro data from FRED (10y Treasury)
            try:
                macro = pdr.DataReader("DGS10", "fred", df.index.min(), df.index.max())
                macro.rename(columns={"DGS10": "Rate10Y"}, inplace=True)
                df = df.join(macro["Rate10Y"], how="left")
            except Exception as e:
                self.error.emit(f"Macro data fetch failed: {e}")

            # Sentiment data
            try:
                sent = fetch_sentiment(self.ticker, df.index.min(), df.index.max())
                df = df.join(sent, how="left")
            except Exception as e:
                self.error.emit(f"Sentiment fetch failed: {e}")
            self.progress.emit(50)
            feats = compute_features(df)
            self.progress.emit(100)
            self.finished.emit(feats)
        except Exception as e:
            self.error.emit(str(e))

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) < config["feature_engineering"]["min_data_points"]:
        raise ValueError("Insufficient data for features.")
    df = df.copy()
    for col in ["Open", "Close", "High", "Low", "Volume"]:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df["Returns"] = df["Close"].pct_change()
    df["LogReturns"] = np.log(df["Close"] / df["Close"].shift(1))

    if "Market_Close" in df.columns:
        df["Market_Returns"] = df["Market_Close"].pct_change()
        df["Market_Close_Lag1"] = df["Market_Close"].shift(1)

    for w in config["feature_engineering"]["windows"]:
        df[f"SMA{w}"] = df["Close"].rolling(w).mean()
        df[f"EMA{w}"] = df["Close"].ewm(span=w, adjust=False).mean()

    bb = BollingerBands(df["Close"],
                        window=config["feature_engineering"]["bb_window"],
                        window_dev=config["feature_engineering"]["bb_dev"])
    df["BB_Upper"] = bb.bollinger_hband()
    df["BB_Lower"] = bb.bollinger_lband()
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["Close"]
    df["BB_Percent"] = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"] + 1e-8)

    rsi = RSIIndicator(df["Close"], window=config["feature_engineering"]["rsi_window"])
    df["RSI14"] = rsi.rsi()

    macd = MACD(df["Close"])
    df["MACD"] = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Hist"] = macd.macd_diff()

    adx = ADXIndicator(df["High"], df["Low"], df["Close"],
                       window=config["feature_engineering"]["adx_window"])
    df["ADX"] = adx.adx()

    cci = CCIIndicator(df["High"], df["Low"], df["Close"],
                       window=config["feature_engineering"]["cci_window"])
    df["CCI"] = cci.cci()

    obv = OnBalanceVolumeIndicator(close=df["Close"], volume=df["Volume"])
    df["OBV"] = obv.on_balance_volume()

    vwap_w = config["feature_engineering"].get("vwap_window", 20)
    df[f"Rolling_Std_{vwap_w}"] = df["Close"].rolling(vwap_w).std()
    df["Close_Lag1"] = df["Close"].shift(1)
    df["Momentum_5"] = df["Close"] - df["Close"].shift(5)
    df[f"VWAP_{vwap_w}"] = (df["Close"] * df["Volume"]).rolling(vwap_w).sum() / df["Volume"].rolling(vwap_w).sum()

    # Features based on the Open column
    df["Open_Lag1"] = df["Open"].shift(1)
    df["Open_Pct_Change"] = df["Open"].pct_change()
    df["Open_Close_Diff"] = df["Open"] - df["Close"]

    # Additional engineered features
    df["High_Low_Pct"] = (df["High"] - df["Low"]) / df["Close"]
    df["Open_Close_Pct"] = (df["Close"] - df["Open"]) / df["Open"]
    df["Volatility_5"] = df["Returns"].rolling(5).std()
    df["Volume_MA5"] = df["Volume"].rolling(5).mean()
    dow = df.index.dayofweek
    df["DOW_Sin"] = np.sin(2 * np.pi * dow / 6)
    df["DOW_Cos"] = np.cos(2 * np.pi * dow / 6)

    # Preserve latest rows even if some joined data is missing
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    fundamental_cols = ["TrailingPE", "ForwardPE", "PriceToBook", "TrailingEPS"]
    for col in fundamental_cols:
        if col in df.columns and df[col].isna().all():
            df.drop(columns=col, inplace=True)
    # Drop feature columns that remain completely empty
    df.dropna(axis=1, how="all", inplace=True)
    return df.dropna()
