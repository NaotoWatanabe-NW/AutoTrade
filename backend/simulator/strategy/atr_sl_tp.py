import pandas as pd
from .base import BaseStrategy


class ATRSLTPStrategy(BaseStrategy):
    """
    MA Cross エントリー + ATR ベースの SL/TP。
    シグナル変化でエントリーし、ATR 倍率で計算した SL/TP 価格に
    到達した時点でバックテストエンジンが決済する。
    """

    def __init__(
        self,
        short_window: int   = 20,
        long_window:  int   = 50,
        sl_mult:      float = 1.5,
        tp_mult:      float = 3.0,
    ):
        self.short_window = short_window
        self.long_window  = long_window
        self.sl_mult      = sl_mult
        self.tp_mult      = tp_mult

    @property
    def name(self) -> str:
        return "ATR SL/TP"

    @property
    def param_schema(self) -> dict:
        return {
            "short_window": {"type": "int",   "default": 20,  "min": 5,   "max": 100,  "label": "短期MA期間"},
            "long_window":  {"type": "int",   "default": 50,  "min": 20,  "max": 300,  "label": "長期MA期間"},
            "sl_mult":      {"type": "float", "default": 1.5, "min": 0.5, "max": 5.0,  "label": "SL ATR倍率"},
            "tp_mult":      {"type": "float", "default": 3.0, "min": 0.5, "max": 10.0, "label": "TP ATR倍率"},
        }

    @property
    def sl_atr_mult(self) -> float:
        return self.sl_mult

    @property
    def tp_atr_mult(self) -> float:
        return self.tp_mult

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """MA Cross のエントリーシグナルを返す。SL/TP 決済はエンジン側が担当する。"""
        short_ma = df["Close"].rolling(self.short_window).mean()
        long_ma  = df["Close"].rolling(self.long_window).mean()

        position = 0
        signals  = []
        for i in range(len(df)):
            if pd.isna(short_ma.iloc[i]) or pd.isna(long_ma.iloc[i]):
                signals.append(0)
                continue
            if short_ma.iloc[i] > long_ma.iloc[i]:
                position = 1
            elif short_ma.iloc[i] < long_ma.iloc[i]:
                position = -1
            signals.append(position)

        return pd.Series(signals, index=df.index, dtype=int)
