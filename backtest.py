# backtest.py
import pandas as pd
import vectorbt as vbt

def run_backtest(
    close_series: pd.Series,
    init_cash: float = 100_000
) -> dict:
    """
    Perform an always‐hold backtest on the given close price Series.
    Infers a frequency for annualized metrics without altering the index.
    Returns a dict of performance metrics.
    """
    # 1) Ensure a DatetimeIndex
    if not isinstance(close_series.index, pd.DatetimeIndex):
        close_series.index = pd.DatetimeIndex(close_series.index)

    # 2) Infer frequency or default to business-day
    freq = pd.infer_freq(close_series.index)
    if freq is None:
        freq = "B"  # business day fallback

    # 3) Run portfolio hold strategy entirely in memory
    pf = vbt.Portfolio.from_holding(
        close_series,
        init_cash=init_cash
    )

    # 4) Compute metrics, passing freq explicitly
    metrics = {
        "Sharpe": pf.sharpe_ratio(freq=freq),
        "Sortino": pf.sortino_ratio(freq=freq),
        "Max Drawdown": pf.max_drawdown(),
        "Turnover": pf.turnover(),
    }
    return metrics
