import pandas as pd
import pytest


def make_df(prices: list[float], start: str = "2024-01-01", freq: str = "h") -> pd.DataFrame:
    """終値が prices と一致するシンプルな OHLCV DataFrame を作成する。"""
    idx = pd.date_range(start=start, periods=len(prices), freq=freq, tz="Asia/Tokyo")
    p = pd.Series(prices, index=idx, dtype=float)
    return pd.DataFrame(
        {"Open": p, "High": p * 1.001, "Low": p * 0.999, "Close": p, "Volume": 0.0}
    )
