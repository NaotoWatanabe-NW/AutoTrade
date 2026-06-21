import pandas as pd
from .base import BaseStrategy


class MACrossStrategy(BaseStrategy):
    def __init__(self, short_window: int = 20, long_window: int = 50):
        self.short_window = short_window
        self.long_window = long_window

    @property
    def name(self) -> str:
        return "MA Cross"

    @property
    def param_schema(self) -> dict:
        return {
            "short_window": {"type": "int", "default": 20, "min": 5, "max": 100, "label": "短期MA"},
            "long_window":  {"type": "int", "default": 50, "min": 20, "max": 300, "label": "長期MA"},
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        short_ma = df["Close"].rolling(self.short_window).mean()
        long_ma  = df["Close"].rolling(self.long_window).mean()

        signal = pd.Series(0, index=df.index, dtype=int)
        signal[short_ma > long_ma] = 1
        signal[short_ma < long_ma] = -1
        # ウィンドウ確立前は0
        signal[: self.long_window - 1] = 0
        return signal
