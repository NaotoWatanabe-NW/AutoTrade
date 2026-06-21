"""ブレイクアウト中核（Donchianシグナル・損益）の単体テスト。"""
import numpy as np
import pandas as pd

from ml.breakout import breakout_trades, donchian_signals


def _ohlcv(prices, highs=None, lows=None):
    s = pd.Series(prices, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(prices), freq="5min", tz="UTC")
    s.index = idx
    h = pd.Series(highs, index=idx, dtype=float) if highs is not None else s
    l = pd.Series(lows, index=idx, dtype=float) if lows is not None else s
    return pd.DataFrame({"Open": s, "High": h, "Low": l, "Close": s, "Volume": 0.0})


class TestDonchianSignals:
    def test_long_signal_on_upside_break_only(self):
        # 100が続いた後 101 で上抜け。ブレイク足のみ +1、それ以前は 0。
        df = _ohlcv([100, 100, 100, 100, 101])
        side = donchian_signals(df, lookback=3)
        assert side.iloc[4] == 1
        assert (side.iloc[:4] == 0).all()

    def test_short_signal_on_downside_break(self):
        df = _ohlcv([100, 100, 100, 100, 99])
        side = donchian_signals(df, lookback=3)
        assert side.iloc[4] == -1

    def test_signal_is_causal_excludes_current_bar(self):
        # チャネルは直前(<t)のみ。今日の高値が過去最高でも、それ自身では基準にならない
        df = _ohlcv([100, 101, 102, 103, 104])  # 単調上昇
        side = donchian_signals(df, lookback=3)
        # 各バーは「直前3本の最高」を終値が超えれば +1。単調増なので超え続ける。
        # ただし最初の lookback 本は NaN チャネル→0
        assert side.iloc[0] == 0 and side.iloc[1] == 0 and side.iloc[2] == 0
        assert side.iloc[3] == 1 and side.iloc[4] == 1


class TestBreakoutTrades:
    def test_short_break_followed_by_drop_is_profitable(self):
        # 下抜け後に大きく下落 → ショートは黒字（コスト控除後でも正）
        prices = [100] * 5 + [99.0, 98.0, 97.0, 96.0, 95.0, 94.0]
        df = _ohlcv(prices)
        trades = breakout_trades(df, lookback=3, k=1.0, horizon=4, atr_period=3, cost=0.0)
        assert len(trades) >= 1
        first = trades.iloc[0]
        assert first["side"] == -1
        assert first["pnl"] > 0   # ショートで下落を取れている

    def test_pnl_includes_cost(self):
        prices = [100] * 5 + [101.0, 102.0, 103.0, 104.0, 105.0]
        df = _ohlcv(prices)
        free = breakout_trades(df, lookback=3, k=1.0, horizon=4, atr_period=3, cost=0.0)
        costly = breakout_trades(df, lookback=3, k=1.0, horizon=4, atr_period=3, cost=0.01)
        assert costly.iloc[0]["pnl"] < free.iloc[0]["pnl"]
