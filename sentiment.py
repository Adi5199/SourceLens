import pandas as pd
import requests
from datetime import datetime
from utils import load_config

config = load_config()


def fetch_sentiment(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fetch sentiment scores from an external API."""
    url = config.get("sentiment", {}).get("api_url", "https://example.com/api/sentiment")



def fetch_sentiment(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fetch sentiment scores from an external API (placeholder)."""
    url = "https://example.com/api/sentiment"

    params = {
        "ticker": ticker,
        "start": start.strftime("%Y-%m-%d"),
        "end": end.strftime("%Y-%m-%d"),
    }
    try:
        resp = requests.get(url, params=params, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        df = pd.DataFrame(data)
        df.index = pd.to_datetime(df["date"])
        return df[["sentiment"]].rename(columns={"sentiment": "Sentiment"})
    except Exception:
        # Fallback: return zero sentiment
        idx = pd.date_range(start, end, freq="B")
        return pd.DataFrame({"Sentiment": 0.0}, index=idx)
