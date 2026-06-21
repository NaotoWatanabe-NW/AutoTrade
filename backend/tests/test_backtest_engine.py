"""バックテストエンジンの単体テスト。
MockStrategy を使って戦略ロジックとエンジンロジックを分離して検証する。
"""
import pandas as pd
import pytest
from tests.conftest import make_df
from simulator.strategy.base import BaseStrategy
from simulator.backtest_engine import run_backtest, DEFAULT_POSITION_PCT as BASE_POSITION_PCT, DEFAULT_LEVERAGE


class MockStrategy(BaseStrategy):
    """テスト用の固定シグナル戦略。"""

    def __init__(self, signals: list[int]):
        self._signals = signals

    @property
    def name(self) -> str:
        return "Mock"

    @property
    def param_schema(self) -> dict:
        return {}

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self._signals, index=df.index, dtype=int)


INITIAL = 1_000_000.0


class TestNoTrades:
    """シグナルが終始 0 の場合: 取引なし・資本変動なし。"""

    def setup_method(self):
        prices = [100.0] * 10
        df = make_df(prices)
        self.result = run_backtest(df, MockStrategy([0] * 10), INITIAL)

    def test_no_trades(self):
        assert self.result["trades"] == []

    def test_capital_unchanged(self):
        last = self.result["equity_curve"][-1]["equity"]
        assert last == INITIAL

    def test_equity_curve_not_empty(self):
        assert len(self.result["equity_curve"]) > 0


class TestSingleLongTrade:
    """シグナル: 最初の 5 本は 0、残り 5 本は 1。
    最終バーで強制決済される 1 トレードが発生する。
    """

    ENTRY = 100.0
    EXIT  = 110.0

    def setup_method(self):
        prices  = [100.0] * 5 + [self.ENTRY] + [105.0] * 3 + [self.EXIT]
        signals = [0]     * 5 + [1]           + [1]      * 3 + [1]
        df = make_df(prices)
        self.result = run_backtest(df, MockStrategy(signals), INITIAL)

    def test_one_trade(self):
        assert len(self.result["trades"]) == 1

    def test_direction_is_long(self):
        assert self.result["trades"][0]["direction"] == "Long"

    def test_pnl_is_positive(self):
        assert self.result["trades"][0]["pnl"] > 0

    def test_pnl_matches_formula(self):
        trade = self.result["trades"][0]
        expected_pnl_pct = (self.EXIT - self.ENTRY) / self.ENTRY
        expected_pnl = INITIAL * BASE_POSITION_PCT * expected_pnl_pct
        assert abs(trade["pnl"] - round(expected_pnl, 2)) < 0.01

    def test_final_capital_equals_initial_plus_pnl(self):
        pnl = self.result["trades"][0]["pnl"]
        assert abs(self.result["equity_curve"][-1]["equity"] - (INITIAL + pnl)) < 0.01

    def test_trade_has_units(self):
        trade = self.result["trades"][0]
        assert "units" in trade
        assert trade["units"] > 0

    def test_trade_has_margin_and_notional(self):
        trade = self.result["trades"][0]
        assert "margin" in trade
        assert "notional" in trade
        expected_margin = INITIAL * BASE_POSITION_PCT
        assert abs(trade["margin"] - expected_margin) < 1.0
        # レバレッジ1倍なので margin == notional
        assert abs(trade["notional"] - trade["margin"]) < 1.0

    def test_trade_has_position_size_pct(self):
        trade = self.result["trades"][0]
        assert "position_size_pct" in trade
        assert abs(trade["position_size_pct"] - BASE_POSITION_PCT * 100) < 0.01


class TestLeverage:
    """レバレッジが PnL と notional に正しく反映されること。"""

    ENTRY = 100.0
    EXIT  = 110.0

    def _run(self, lev: float):
        prices  = [100.0] * 5 + [self.ENTRY] + [105.0] * 3 + [self.EXIT]
        signals = [0]     * 5 + [1]           + [1]      * 3 + [1]
        df = make_df(prices)
        return run_backtest(df, MockStrategy(signals), INITIAL, leverage=lev)

    def test_leverage_multiplies_notional(self):
        r1 = self._run(1.0)
        r5 = self._run(5.0)
        assert abs(r5["trades"][0]["notional"] - r1["trades"][0]["notional"] * 5) < 1.0

    def test_leverage_multiplies_pnl(self):
        r1 = self._run(1.0)
        r5 = self._run(5.0)
        assert abs(r5["trades"][0]["pnl"] - r1["trades"][0]["pnl"] * 5) < 0.1

    def test_margin_call_caps_loss(self):
        """価格が急落してレバレッジ分の損失が証拠金を超える場合、損失が証拠金上限で打ち切られること。"""
        # 10倍レバレッジで10%以上下落 → 証拠金全損になるはず
        prices  = [100.0] * 3 + [100.0] + [100.0] * 3 + [5.0]   # 95%下落
        signals = [0]     * 3 + [1]     + [1]     * 3 + [1]
        df = make_df(prices)
        result = run_backtest(df, MockStrategy(signals), INITIAL, leverage=10.0, base_position_pct=0.1)
        trade = result["trades"][0]
        # PnL の損失は証拠金(INITIAL × 0.1)を超えてはいけない
        assert trade["pnl"] >= -trade["margin"]


class TestCustomPositionPct:
    """証拠金割合を変更した場合に notional と PnL が比例すること。"""

    def _run(self, pct: float):
        prices  = [100.0] * 5 + [100.0] + [100.0] * 3 + [110.0]
        signals = [0]     * 5 + [1]     + [1]     * 3 + [1]
        df = make_df(prices)
        return run_backtest(df, MockStrategy(signals), INITIAL, base_position_pct=pct)

    def test_margin_proportional_to_pct(self):
        r10 = self._run(0.10)
        r20 = self._run(0.20)
        assert abs(r20["trades"][0]["margin"] / r10["trades"][0]["margin"] - 2.0) < 0.01

    def test_pnl_proportional_to_pct(self):
        r10 = self._run(0.10)
        r20 = self._run(0.20)
        assert abs(r20["trades"][0]["pnl"] / r10["trades"][0]["pnl"] - 2.0) < 0.01


class TestSingleShortTrade:
    """ショートトレード: 価格が下落すると利益になること。"""

    ENTRY = 100.0
    EXIT  = 90.0

    def setup_method(self):
        prices  = [100.0] * 3 + [self.ENTRY] + [95.0] * 3 + [self.EXIT]
        signals = [0]     * 3 + [-1]          + [-1]   * 3 + [-1]
        df = make_df(prices)
        self.result = run_backtest(df, MockStrategy(signals), INITIAL)

    def test_direction_is_short(self):
        assert self.result["trades"][0]["direction"] == "Short"

    def test_pnl_is_positive(self):
        assert self.result["trades"][0]["pnl"] > 0

    def test_pnl_matches_formula(self):
        trade = self.result["trades"][0]
        expected_pnl_pct = (self.EXIT - self.ENTRY) / self.ENTRY * (-1)
        expected_pnl = INITIAL * BASE_POSITION_PCT * expected_pnl_pct
        assert abs(trade["pnl"] - round(expected_pnl, 2)) < 0.01


class TestSignalFlip:
    """シグナルが Long → Short に反転するとき、決済と新規オープンが発生すること。"""

    def setup_method(self):
        prices  = [100.0] * 5 + [110.0] * 5
        signals = [1]     * 5 + [-1]    * 5
        df = make_df(prices)
        self.result = run_backtest(df, MockStrategy(signals), INITIAL)

    def test_two_trades(self):
        assert len(self.result["trades"]) == 2

    def test_first_trade_is_long(self):
        assert self.result["trades"][0]["direction"] == "Long"

    def test_second_trade_is_short(self):
        assert self.result["trades"][1]["direction"] == "Short"


class TestATRSizing:
    """ATR ベースのサイジングで position_size_pct が変動すること。"""

    def setup_method(self):
        # 前半: 価格変動小 (低ボラ) → ATR 小 → 大きめポジション
        # 後半: 価格変動大 (高ボラ) → ATR 大 → 小さめポジション
        low_vol  = [100.0 + (i % 2) * 0.1 for i in range(30)]
        high_vol = [100.0 + (i % 2) * 5.0 for i in range(30)]
        prices   = low_vol + high_vol
        signals  = [0] * 14 + [1] * 16 + [0] * 14 + [-1] * 16
        df = make_df(prices)
        self.result_atr   = run_backtest(df, MockStrategy(signals), INITIAL, sizing_method="atr")
        self.result_fixed = run_backtest(df, MockStrategy(signals), INITIAL, sizing_method="fixed")

    def test_atr_trades_have_position_size_pct(self):
        for t in self.result_atr["trades"]:
            assert "position_size_pct" in t

    def test_fixed_all_same_size(self):
        sizes = {t["position_size_pct"] for t in self.result_fixed["trades"]}
        assert len(sizes) == 1  # 全部同じ値

    def test_atr_sizes_vary(self):
        sizes = {t["position_size_pct"] for t in self.result_atr["trades"]}
        # ATR サイジングでは低ボラ・高ボラで異なるサイズになるはず
        assert len(sizes) > 1


class TestEquityCurveStructure:
    """equity_curve の形式を検証する。"""

    def setup_method(self):
        prices  = [100.0] * 20
        signals = [0]     * 20
        df = make_df(prices, freq="D")
        self.result = run_backtest(df, MockStrategy(signals), INITIAL)

    def test_each_item_has_date_and_equity(self):
        for item in self.result["equity_curve"]:
            assert "date" in item
            assert "equity" in item

    def test_date_format(self):
        date_str = self.result["equity_curve"][0]["date"]
        parts = date_str.split("-")
        assert len(parts) == 3 and len(parts[0]) == 4

    def test_result_has_strategy_name(self):
        assert self.result["strategy"] == "Mock"

    def test_result_has_metrics(self):
        assert "metrics" in self.result
