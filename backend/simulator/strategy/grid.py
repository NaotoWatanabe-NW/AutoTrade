import pandas as pd
from .base import BaseStrategy


class GridStrategy(BaseStrategy):
    """
    チャネル・グリッド戦略。
    直近 channel_period バーの高値・安値をグリッドに均等分割し、
    価格位置に応じてロング / ショート / フラットを返す。
    下位 entry_zones ゾーンでロング、上位 entry_zones ゾーンでショート。
    """

    def __init__(
        self,
        channel_period: int = 50,
        grid_levels:    int = 5,
        entry_zones:    int = 1,
    ):
        self.channel_period = channel_period
        self.grid_levels    = grid_levels
        self.entry_zones    = entry_zones

    @property
    def name(self) -> str:
        return "Grid"

    @property
    def param_schema(self) -> dict:
        return {
            "channel_period": {"type": "int", "default": 50, "min": 20, "max": 200, "label": "チャネル期間"},
            "grid_levels":    {"type": "int", "default": 5,  "min": 3,  "max": 10,  "label": "グリッド分割数"},
            "entry_zones":    {"type": "int", "default": 1,  "min": 1,  "max": 3,   "label": "エントリーゾーン数"},
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        rolling_high = df["High"].rolling(self.channel_period).max()
        rolling_low  = df["Low"].rolling(self.channel_period).min()

        signals = []
        for i in range(len(df)):
            if pd.isna(rolling_high.iloc[i]):
                signals.append(0)
                continue

            ch_high = rolling_high.iloc[i]
            ch_low  = rolling_low.iloc[i]
            close   = df["Close"].iloc[i]

            if ch_high <= ch_low:
                signals.append(0)
                continue

            zone = int((close - ch_low) / (ch_high - ch_low) * self.grid_levels)
            zone = min(zone, self.grid_levels - 1)

            if zone < self.entry_zones:
                signals.append(1)
            elif zone >= self.grid_levels - self.entry_zones:
                signals.append(-1)
            else:
                signals.append(0)

        return pd.Series(signals, index=df.index, dtype=int)
