import pandas as pd
from .base import BaseStrategy


class BollingerStrategy(BaseStrategy):
    def __init__(self, window: int = 20, num_std: float = 2.0):
        self.window = window
        self.num_std = num_std

    @property
    def name(self) -> str:
        return "Bollinger Bands"

    @property
    def param_schema(self) -> dict:
        return {
            "window":  {"type": "int",   "default": 20,  "min": 10,  "max": 100, "label": "期間"},
            "num_std": {"type": "float", "default": 2.0, "min": 1.0, "max": 3.0, "label": "標準偏差倍率"},
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        ma    = df["Close"].rolling(self.window).mean()
        std   = df["Close"].rolling(self.window).std()
        upper = ma + self.num_std * std
        lower = ma - self.num_std * std

        position = 0
        signals = []
        for i in range(len(df)):
            close = df["Close"].iloc[i]
            if pd.isna(ma.iloc[i]):
                signals.append(0)
                continue
            if close < lower.iloc[i]:
                position = 1
            elif close > upper.iloc[i]:
                position = -1
            elif position == 1 and close >= ma.iloc[i]:
                position = 0
            elif position == -1 and close <= ma.iloc[i]:
                position = 0
            signals.append(position)
        return pd.Series(signals, index=df.index, dtype=int)
