"""spec_06 発注エンジンの単体/結合テスト。

成行+OCO発注、H本での時間決済、1ペア1建玉制御、リスク定率サイズ、フルライフサイクル。
ペーパーブローカー（実装）と組み合わせて検証する。
"""
from datetime import datetime, timedelta, timezone

import pytest

from trader.broker import Bar, ExitReason, Side
from trader.paper_broker import PaperBroker
from trader.engine import TradingEngine, EngineConfig

UTC = timezone.utc
START = datetime(2024, 1, 1, tzinfo=UTC)


def _bar(o, h, l, c, i=0):
    return Bar(time=START + timedelta(minutes=5 * i), open=o, high=h, low=l, close=c)


def _flat_bar(price, i):
    return _bar(price, price, price, price, i)


class TestEntry:
    def setup_method(self):
        self.broker = PaperBroker(10_000.0)
        self.engine = TradingEngine(
            self.broker,
            EngineConfig(risk_pct=0.02, horizon=24, sl_atr_mult=1.0, tp_atr_mult=2.0),
        )

    def test_market_entry_places_bracket_with_atr_levels(self):
        res = self.engine.process_bar("USD_JPY", _flat_bar(150.0, 1), Side.LONG, atr=0.5)
        pos = res.opened
        assert pos is not None
        assert pos.side is Side.LONG
        assert pos.entry_price == 150.0
        assert pos.sl == pytest.approx(150.0 - 1.0 * 0.5)   # 149.5
        assert pos.tp == pytest.approx(150.0 + 2.0 * 0.5)   # 151.0

    def test_position_units_follow_risk_rule(self):
        res = self.engine.process_bar("USD_JPY", _flat_bar(150.0, 1), Side.LONG, atr=0.5)
        # risk 200, SL距離 0.5 → 400 units
        assert res.opened.units == pytest.approx(400.0)

    def test_no_entry_on_flat_signal(self):
        res = self.engine.process_bar("USD_JPY", _flat_bar(150.0, 1), None, atr=0.5)
        assert res.opened is None
        assert self.broker.list_open_positions() == []

    def test_no_entry_when_atr_non_positive(self):
        res = self.engine.process_bar("USD_JPY", _flat_bar(150.0, 1), Side.LONG, atr=0.0)
        assert res.opened is None

    def test_one_position_per_pair(self):
        self.engine.process_bar("USD_JPY", _flat_bar(150.0, 1), Side.LONG, atr=0.5)
        res = self.engine.process_bar("USD_JPY", _flat_bar(150.1, 2), Side.LONG, atr=0.5)
        assert res.opened is None
        assert len(self.broker.list_open_positions("USD_JPY")) == 1


class TestTimeExit:
    def test_position_closed_after_horizon_bars(self):
        broker = PaperBroker(10_000.0)
        engine = TradingEngine(
            broker, EngineConfig(horizon=3, sl_atr_mult=5.0, tp_atr_mult=5.0)
        )
        # i=1 で建玉（SL/TP は遠いので発火しない）
        opened = engine.process_bar("USD_JPY", _flat_bar(150.0, 1), Side.LONG, atr=1.0).opened
        assert opened is not None

        # i=2,3 は保有継続、i=4 で age=3 → 時間決済
        assert engine.process_bar("USD_JPY", _flat_bar(150.0, 2), None, atr=1.0).closed == []
        assert engine.process_bar("USD_JPY", _flat_bar(150.0, 3), None, atr=1.0).closed == []
        res = engine.process_bar("USD_JPY", _flat_bar(150.0, 4), None, atr=1.0)
        assert len(res.closed) == 1
        assert res.closed[0].reason is ExitReason.TIME
        assert broker.list_open_positions() == []

    def test_does_not_time_exit_on_entry_bar(self):
        broker = PaperBroker(10_000.0)
        engine = TradingEngine(broker, EngineConfig(horizon=1, sl_atr_mult=5, tp_atr_mult=5))
        res = engine.process_bar("USD_JPY", _flat_bar(150.0, 1), Side.LONG, atr=1.0)
        assert res.opened is not None
        assert res.closed == []  # 建玉バーでは決済しない


class TestFullLifecycle:
    def test_entry_then_take_profit_updates_balance(self):
        broker = PaperBroker(10_000.0)
        engine = TradingEngine(
            broker, EngineConfig(risk_pct=0.02, horizon=24, sl_atr_mult=1.0, tp_atr_mult=2.0)
        )
        engine.process_bar("USD_JPY", _flat_bar(150.0, 1), Side.LONG, atr=0.5)
        # 次バーで TP(151.0) 到達
        res = engine.process_bar("USD_JPY", _bar(150.0, 151.5, 150.0, 151.0, 2), None, 0.5)
        assert len(res.closed) == 1
        ct = res.closed[0]
        assert ct.reason is ExitReason.TP
        # units 400 × (151.0-150.0) = 400 益
        assert ct.pnl == pytest.approx(400.0)
        assert broker.get_balance() == pytest.approx(10_400.0)

    def test_can_reenter_after_position_closed(self):
        broker = PaperBroker(10_000.0)
        engine = TradingEngine(
            broker, EngineConfig(risk_pct=0.02, horizon=24, sl_atr_mult=1.0, tp_atr_mult=2.0)
        )
        engine.process_bar("USD_JPY", _flat_bar(150.0, 1), Side.LONG, atr=0.5)
        engine.process_bar("USD_JPY", _bar(150.0, 151.5, 150.0, 151.0, 2), None, 0.5)  # TP決済
        # 建玉が無くなったので再エントリー可能
        res = engine.process_bar("USD_JPY", _flat_bar(151.0, 3), Side.SHORT, atr=0.5)
        assert res.opened is not None
        assert res.opened.side is Side.SHORT
