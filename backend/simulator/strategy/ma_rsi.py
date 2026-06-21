import pandas as pd
from .base import BaseStrategy


class MARSIStrategy(BaseStrategy):
    """
    MA Cross + RSI フィルター複合戦略。
    MA がトレンド方向を決定し、RSI が過熱していない時だけエントリーする。

    ロング条件 : 短期MA > 長期MA かつ RSI < rsi_upper
    ショート条件: 短期MA < 長期MA かつ RSI > rsi_lower
    フラット   : 上記どちらも満たさない場合

    RSI が過熱域に入るとポジションをクローズし、解消されるまで待機する。
    これにより MA Cross 単体より過熱域でのエントリーを抑制できる。
    """

    def __init__(
        self,
        short_window: int = 20,
        long_window:  int = 50,
        rsi_period:   int = 14,
        rsi_upper:    int = 65,
        rsi_lower:    int = 35,
    ):
        self.short_window = short_window
        self.long_window  = long_window
        self.rsi_period   = rsi_period
        self.rsi_upper    = rsi_upper
        self.rsi_lower    = rsi_lower

    @property
    def name(self) -> str:
        return "MA+RSI"

    @property
    def param_schema(self) -> dict:
        return {
            "short_window": {"type": "int", "default": 20, "min": 5,  "max": 100, "label": "短期MA期間"},
            "long_window":  {"type": "int", "default": 50, "min": 20, "max": 300, "label": "長期MA期間"},
            "rsi_period":   {"type": "int", "default": 14, "min": 5,  "max": 50,  "label": "RSI期間"},
            "rsi_upper":    {"type": "int", "default": 65, "min": 50, "max": 85,  "label": "RSI上限(ロング停止)"},
            "rsi_lower":    {"type": "int", "default": 35, "min": 15, "max": 50,  "label": "RSI下限(ショート停止)"},
        }

    def _calc_rsi(self, series: pd.Series) -> pd.Series:
        delta = series.diff()
        gain  = delta.clip(lower=0).ewm(com=self.rsi_period - 1, adjust=False).mean()
        loss  = (-delta.clip(upper=0)).ewm(com=self.rsi_period - 1, adjust=False).mean()
        rs    = gain / loss
        return (100 - (100 / (1 + rs))).fillna(50.0)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        short_ma = df["Close"].rolling(self.short_window).mean()
        long_ma  = df["Close"].rolling(self.long_window).mean()
        rsi      = self._calc_rsi(df["Close"])

        signals = []
        for i in range(len(df)):
            if pd.isna(short_ma.iloc[i]) or pd.isna(long_ma.iloc[i]):
                signals.append(0)
                continue

            ma_long  = short_ma.iloc[i] > long_ma.iloc[i]
            ma_short = short_ma.iloc[i] < long_ma.iloc[i]
            r        = rsi.iloc[i]

            if ma_long and r < self.rsi_upper:
                signals.append(1)
            elif ma_short and r > self.rsi_lower:
                signals.append(-1)
            else:
                signals.append(0)

        return pd.Series(signals, index=df.index, dtype=int)
