import pandas as pd
from .base import BaseStrategy


class BreakoutATRStrategy(BaseStrategy):
    """
    ブレイクアウト + ATR フィルター複合戦略。
    直近 breakout_period バーの高値/安値を使った Donchian チャネルブレイクアウトに
    ATR フィルターを重ねて偽ブレイクアウトを除外する。

    ロング条件 : 終値 > 前 breakout_period バーの最高値
                 かつ 現在 ATR > atr_multiplier × ATR メジアン
    ショート条件: 終値 < 前 breakout_period バーの最安値
                 かつ 同上
    フラット   : ブレイクアウトなし、または ATR 条件不成立
                 ポジション保有中はブレイクアウト方向と逆のチャネルを下抜け/上抜けで手仕舞い

    ATR メジアンは生成時のデータ全体から計算する(非リアルタイム的だが
    バックテスト用途では許容範囲)。
    """

    def __init__(
        self,
        breakout_period: int   = 20,
        atr_period:      int   = 14,
        atr_multiplier:  float = 1.0,
    ):
        self.breakout_period = breakout_period
        self.atr_period      = atr_period
        self.atr_multiplier  = atr_multiplier

    @property
    def name(self) -> str:
        return "Breakout+ATR"

    @property
    def param_schema(self) -> dict:
        return {
            "breakout_period": {"type": "int",   "default": 20,  "min": 10,  "max": 100, "label": "ブレイクアウト期間"},
            "atr_period":      {"type": "int",   "default": 14,  "min": 5,   "max": 50,  "label": "ATR期間"},
            "atr_multiplier":  {"type": "float", "default": 1.0, "min": 0.5, "max": 3.0, "label": "ATR倍率閾値"},
        }

    def _calc_atr(self, df: pd.DataFrame) -> pd.Series:
        hl = df["High"] - df["Low"]
        hc = (df["High"] - df["Close"].shift()).abs()
        lc = (df["Low"]  - df["Close"].shift()).abs()
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        return tr.rolling(self.atr_period).mean()

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # 前バーまでの高値/安値でチャネルを構成 (shift で現バーを除外)
        prev_high = df["High"].rolling(self.breakout_period).max().shift(1)
        prev_low  = df["Low"].rolling(self.breakout_period).min().shift(1)

        atr        = self._calc_atr(df)
        median_atr = float(atr.median())

        position = 0
        signals  = []
        for i in range(len(df)):
            if pd.isna(prev_high.iloc[i]) or pd.isna(atr.iloc[i]):
                signals.append(0)
                continue

            close     = df["Close"].iloc[i]
            ch_high   = prev_high.iloc[i]
            ch_low    = prev_low.iloc[i]
            atr_val   = float(atr.iloc[i])
            atr_ok    = median_atr > 0 and atr_val >= self.atr_multiplier * median_atr

            if close > ch_high and atr_ok:
                position = 1
            elif close < ch_low and atr_ok:
                position = -1
            elif position == 1 and close < ch_low:
                # ロングポジション保有中に下限チャネルを下抜けたら手仕舞い
                position = 0
            elif position == -1 and close > ch_high:
                # ショートポジション保有中に上限チャネルを上抜けたら手仕舞い
                position = 0

            signals.append(position)

        return pd.Series(signals, index=df.index, dtype=int)
