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
        "Total Return": pf.total_return(),
    }
    return metrics


def run_signal_backtest(close_series: pd.Series, signal: pd.Series, init_cash: float = 100_000) -> dict:
    """Backtest long-only trades based on a signal series of 0/1."""
    if not isinstance(close_series.index, pd.DatetimeIndex):
        close_series.index = pd.DatetimeIndex(close_series.index)
    signal = signal.reindex(close_series.index).fillna(0)
    entries = signal > 0
    exits = signal.shift(1, fill_value=0) > 0
    pf = vbt.Portfolio.from_signals(close_series, entries, exits, init_cash=init_cash)
    freq = pd.infer_freq(close_series.index) or "B"
    metrics = {
        "Sharpe": pf.sharpe_ratio(freq=freq),
        "Sortino": pf.sortino_ratio(freq=freq),
        "Max Drawdown": pf.max_drawdown(),
        "Turnover": pf.turnover(),
        "Total Return": pf.total_return(),
    }
    return metrics


def run_strategy_backtest(
    close_series: pd.Series,
    entries: pd.Series,
    exits: pd.Series,
    init_cash: float = 100_000,
) -> dict:
    """Backtest arbitrary entry/exit signals."""
    if not isinstance(close_series.index, pd.DatetimeIndex):
        close_series.index = pd.DatetimeIndex(close_series.index)
    entries = entries.reindex(close_series.index).fillna(False).astype(bool)
    exits = exits.reindex(close_series.index).fillna(False).astype(bool)
    pf = vbt.Portfolio.from_signals(close_series, entries, exits, init_cash=init_cash)
    freq = pd.infer_freq(close_series.index) or "B"
    metrics = {
        "Sharpe": pf.sharpe_ratio(freq=freq),
        "Sortino": pf.sortino_ratio(freq=freq),
        "Max Drawdown": pf.max_drawdown(),
        "Turnover": pf.turnover(),
        "Total Return": pf.total_return(),
    }
    return metrics
