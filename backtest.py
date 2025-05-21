import vectorbt as vbt

def run_backtest(close_series, init_cash=100_000):
    """
    Perform an always-hold backtest on the given close price Series.
    Returns key performance metrics.
    """
    # Simple “buy and hold” portfolio
    pf = vbt.Portfolio.from_holding(
        close_series,
        init_cash=init_cash
    )
    return {
        "Sharpe": pf.sharpe_ratio(),
        "Sortino": pf.sortino_ratio(),
        "Max Drawdown": pf.max_drawdown(),
        "Turnover": pf.turnover(),
    }
