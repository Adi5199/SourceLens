import pandas as pd


def _align(df: pd.DataFrame, preds):
    """Return preds as Series aligned to df if possible."""
    if preds is None:
        return pd.Series(index=df.index, dtype=float)
    if isinstance(preds, pd.Series):
        if len(preds) == len(df):
            return preds.reindex(df.index)
    return pd.Series(preds[: len(df)], index=df.index)


def trend_following(df: pd.DataFrame, preds=None) -> pd.Series:
    """Simple trend-following strategy using moving averages."""
    signal = pd.Series(0, index=df.index)
    p = _align(df, preds)
    if {"SMA20", "SMA50"} <= set(df.columns):
        cond = (df["Close"] > df["SMA20"]) & (df["SMA20"] > df["SMA50"])
        if not p.isna().all():
            cond &= p > df["Close"]
        signal[cond] = 1
    return signal


def mean_reversion(df: pd.DataFrame, preds=None) -> pd.Series:
    """Mean reversion based on Bollinger Bands and RSI."""
    signal = pd.Series(0, index=df.index)
    p = _align(df, preds)
    required = {"BB_Lower", "RSI14"}
    if required <= set(df.columns):
        cond = (df["Close"] < df["BB_Lower"]) & (df["RSI14"] < 30)
        if not p.isna().all():
            cond &= p > df["Close"]
        signal[cond] = 1
    return signal


def momentum(df: pd.DataFrame, preds=None) -> pd.Series:
    """Momentum strategy using RSI and recent returns."""
    signal = pd.Series(0, index=df.index)
    p = _align(df, preds)
    if "RSI14" in df.columns:
        cond = df["RSI14"] > 55
        if "Momentum_5" in df.columns:
            cond &= df["Momentum_5"] > 0
        if not p.isna().all():
            cond &= p > df["Close"]
        signal[cond] = 1
    return signal


def pairs_trading(df_x: pd.DataFrame, df_y: pd.DataFrame) -> pd.DataFrame:
    """Pairs trading on spread z-score."""
    common = df_x.index.intersection(df_y.index)
    x = df_x.loc[common, "Close"]
    y = df_y.loc[common, "Close"]
    spread = x - y
    z = (spread - spread.mean()) / (spread.std() + 1e-8)
    long_x = (z < -1).astype(int)
    long_y = (z > 1).astype(int)
    return pd.DataFrame({"long_x": long_x, "long_y": long_y}, index=common)


def volatility_breakout(df: pd.DataFrame, preds=None) -> pd.Series:
    """Volatility breakout using Bollinger band width."""
    signal = pd.Series(0, index=df.index)
    p = _align(df, preds)
    required = {"BB_Width", "High"}
    if required <= set(df.columns):
        width_ma = df["BB_Width"].rolling(20).mean()
        breakout = (df["BB_Width"] > width_ma * 1.5) & (df["Close"] > df["High"].shift(1))
        if not p.isna().all():
            breakout &= p > df["Close"]
        signal[breakout] = 1
    return signal

