"""spec_06 ペーパーブローカーの単体テスト。

OCO ブラケットの約定価格・PnL・残高更新・同一バー両到達(SL優先)・spread を検証する。
"""
from datetime import datetime, timezone

import pytest

from trader.broker import Bar, ExitReason, Side
from trader.paper_broker import PaperBroker

UTC = timezone.utc
T0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
T1 = datetime(2024, 1, 1, 0, 5, tzinfo=UTC)


def _bar(o, h, l, c, t=T1):
    return Bar(time=t, open=o, high=h, low=l, close=c)


class TestLongBracket:
    def setup_method(self):
        self.broker = PaperBroker(10_000.0)
        self.pos = self.broker.open_bracket(
            "USD_JPY", Side.LONG, units=100, entry_price=150.0,
            sl_price=149.0, tp_price=152.0, open_time=T0,
        )

    def test_take_profit_fills_at_tp_with_profit(self):
        closed = self.broker.on_bar("USD_JPY", _bar(150, 152.5, 150, 151))
        assert len(closed) == 1
        ct = closed[0]
        assert ct.reason is ExitReason.TP
        assert ct.exit_price == 152.0
        assert ct.pnl == pytest.approx((152.0 - 150.0) * 100)
        assert self.broker.get_balance() == pytest.approx(10_000 + 200)

    def test_stop_loss_fills_at_sl_with_loss(self):
        closed = self.broker.on_bar("USD_JPY", _bar(150, 150, 148.5, 149))
        assert len(closed) == 1
        ct = closed[0]
        assert ct.reason is ExitReason.SL
        assert ct.exit_price == 149.0
        assert ct.pnl == pytest.approx((149.0 - 150.0) * 100)

    def test_no_touch_keeps_position_open(self):
        closed = self.broker.on_bar("USD_JPY", _bar(150, 151.5, 149.5, 150.5))
        assert closed == []
        assert len(self.broker.list_open_positions()) == 1

    def test_same_bar_both_touch_prefers_stop_loss(self):
        # 高値はTP超、安値はSL割れ → 保守的に SL を採用
        closed = self.broker.on_bar("USD_JPY", _bar(150, 152.5, 148.5, 150))
        assert closed[0].reason is ExitReason.SL


class TestShortBracket:
    def setup_method(self):
        self.broker = PaperBroker(10_000.0)
        self.broker.open_bracket(
            "USD_JPY", Side.SHORT, units=100, entry_price=150.0,
            sl_price=151.0, tp_price=148.0, open_time=T0,
        )

    def test_take_profit_when_price_falls(self):
        closed = self.broker.on_bar("USD_JPY", _bar(150, 150, 147.5, 148.5))
        ct = closed[0]
        assert ct.reason is ExitReason.TP
        assert ct.exit_price == 148.0
        assert ct.pnl == pytest.approx((150.0 - 148.0) * 100)  # ショート利益

    def test_stop_loss_when_price_rises(self):
        closed = self.broker.on_bar("USD_JPY", _bar(150, 151.5, 150, 151))
        ct = closed[0]
        assert ct.reason is ExitReason.SL
        assert ct.pnl == pytest.approx((150.0 - 151.0) * 100)  # ショート損失


class TestOCOAndSpread:
    def test_filling_one_barrier_cancels_the_other(self):
        broker = PaperBroker(10_000.0)
        broker.open_bracket("USD_JPY", Side.LONG, 100, 150.0, 149.0, 152.0, T0)
        broker.on_bar("USD_JPY", _bar(150, 152.5, 150, 151))  # TP約定
        # OCO: 残り建玉なし。次バーで SL 価格を割っても新たな約定は起きない
        closed2 = broker.on_bar("USD_JPY", _bar(149, 149, 148, 148))
        assert closed2 == []
        assert broker.list_open_positions() == []

    def test_spread_reduces_pnl_on_both_sides(self):
        broker = PaperBroker(10_000.0, spread=0.02)
        broker.open_bracket("USD_JPY", Side.LONG, 100, 150.0, 149.0, 152.0, T0)
        # 建玉: 150 + 0.01 = 150.01。TP決済: 152 - 0.01 = 151.99
        ct = broker.on_bar("USD_JPY", _bar(150, 152.5, 150, 151))[0]
        assert ct.entry_price == pytest.approx(150.01)
        assert ct.exit_price == pytest.approx(151.99)
        assert ct.pnl == pytest.approx((151.99 - 150.01) * 100)


class TestListOpenPositions:
    def test_filters_by_pair(self):
        broker = PaperBroker(10_000.0)
        broker.open_bracket("USD_JPY", Side.LONG, 100, 150.0, 149.0, 152.0, T0)
        broker.open_bracket("EUR_USD", Side.SHORT, 100, 1.10, 1.11, 1.08, T0)
        assert len(broker.list_open_positions()) == 2
        assert len(broker.list_open_positions("USD_JPY")) == 1
        assert broker.list_open_positions("USD_JPY")[0].pair == "USD_JPY"
