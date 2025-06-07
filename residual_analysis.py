# residual_analysis.py

import matplotlib.pyplot as plt
import pandas as pd

def plot_residuals(dates_test, preds_close, actual_close):
    """
    Plot the residuals (actual - predicted) over time and as a histogram.
    
    Parameters:
    - dates_test: array-like of datetime-like objects (length N)
    - preds_close: array-like of predicted Close prices (length N)
    - actual_close: array-like of actual Close prices (length N)
    """
    # 1) Build DataFrame
    df = pd.DataFrame({
        "predicted": preds_close,
        "actual":    actual_close
    }, index=pd.DatetimeIndex(dates_test))
    df["residual"] = df["actual"] - df["predicted"]

    # 2a) Time-series plot of residuals
    plt.figure(figsize=(10, 4))
    plt.plot(df.index, df["residual"], marker="o", linestyle="-", label="Residual")
    plt.axhline(0, color="gray", linewidth=1, linestyle="--")
    plt.title("Prediction Residuals Over Time")
    plt.ylabel("Actual − Predicted (₹)")
    plt.xlabel("Date")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 2b) Histogram of residuals
    plt.figure(figsize=(6, 4))
    plt.hist(df["residual"], bins=20, edgecolor="black")
    plt.title("Distribution of Residuals")
    plt.xlabel("Actual − Predicted (₹)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # ─── Example usage ──────────────────────────────────────────────────────────
    # Replace the following with your real test arrays:
    #
    # dates_test   = [...]  # list of datetime.date or pd.Timestamp
    # preds_close  = [...]  # list/array of model’s predicted closes
    # actual_close = [...]  # list/array of true closes
    #
    # For example, if you’ve run TestWorker in your UI and stored:
    #   self.test_dates, self.test_preds, self.test_actuals
    # you could import them here instead of hard-coding.

    # Dummy placeholder data (for demonstration only)
    import datetime
    import numpy as np
    dates_test   = pd.date_range(end=datetime.date.today(), periods=30, freq='B')
    actual_close = np.linspace(100, 110, 30) + np.random.normal(0, 1, 30)
    preds_close  = actual_close + np.random.normal(0, 2, 30)

    plot_residuals(dates_test, preds_close, actual_close)
