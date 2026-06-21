import pandas as pd
from .base import BaseStrategy


class RSIStrategy(BaseStrategy):
    def __init__(self, period: int = 14, overbought: int = 70, oversold: int = 30):
        self.period = period
        self.overbought = overbought
        self.oversold = oversold

    @property
    def name(self) -> str:
        return "RSI"

    @property
    def param_schema(self) -> dict:
        return {
            "period":     {"type": "int", "default": 14, "min": 5,  "max": 50, "label": "RSI期間"},
            "overbought": {"type": "int", "default": 70, "min": 60, "max": 90, "label": "買われすぎ"},
            "oversold":   {"type": "int", "default": 30, "min": 10, "max": 40, "label": "売られすぎ"},
        }

    def _calc_rsi(self, series: pd.Series) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0).ewm(com=self.period - 1, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(com=self.period - 1, adjust=False).mean()
        # loss=0 のとき rs=inf → RSI=100(全勝)、gain=loss=0 のとき NaN → 50(中立)
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50.0)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        rsi = self._calc_rsi(df["Close"])
        position = 0
        signals = []
        for r in rsi:
            if pd.isna(r):
                signals.append(0)
            elif r < self.oversold:
                position = 1
                signals.append(1)
            elif r > self.overbought:
                position = -1
                signals.append(-1)
            else:
                signals.append(position)
        return pd.Series(signals, index=df.index, dtype=int)
