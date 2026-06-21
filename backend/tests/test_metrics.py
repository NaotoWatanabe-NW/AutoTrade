"""メトリクス計算の単体テスト。"""
import math
import pandas as pd
import pytest
from simulator.metrics import calc_metrics


def make_equity(values: list[float], freq: str = "D") -> pd.Series:
    idx = pd.date_range("2024-01-01", periods=len(values), freq=freq, tz="UTC")
    return pd.Series(values, index=idx)


def make_trades(pnls: list[float]) -> list[dict]:
    return [{"pnl": p, "pnl_pct": p / 1000 * 100} for p in pnls]


INITIAL = 1_000_000.0


class TestTotalReturn:
    def test_positive_return(self):
        equity = make_equity([INITIAL, INITIAL * 1.1])
        m = calc_metrics(equity, [], INITIAL)
        assert abs(m["total_return_pct"] - 10.0) < 0.01

    def test_negative_return(self):
        equity = make_equity([INITIAL, INITIAL * 0.9])
        m = calc_metrics(equity, [], INITIAL)
        assert abs(m["total_return_pct"] - (-10.0)) < 0.01

    def test_zero_return(self):
        equity = make_equity([INITIAL] * 5)
        m = calc_metrics(equity, [], INITIAL)
        assert m["total_return_pct"] == 0.0


class TestWinRate:
    def test_all_wins(self):
        trades = make_trades([100, 200, 300])
        equity = make_equity([INITIAL, INITIAL + 600])
        m = calc_metrics(equity, trades, INITIAL)
        assert m["win_rate_pct"] == 100.0

    def test_all_losses(self):
        trades = make_trades([-100, -200])
        equity = make_equity([INITIAL, INITIAL - 300])
        m = calc_metrics(equity, trades, INITIAL)
        assert m["win_rate_pct"] == 0.0

    def test_mixed(self):
        trades = make_trades([100, -50, 200])
        equity = make_equity([INITIAL, INITIAL + 250])
        m = calc_metrics(equity, trades, INITIAL)
        # 2勝1敗 = 66.666...%
        assert abs(m["win_rate_pct"] - 66.7) < 0.1

    def test_no_trades(self):
        equity = make_equity([INITIAL] * 5)
        m = calc_metrics(equity, [], INITIAL)
        assert m["win_rate_pct"] == 0.0
        assert m["n_trades"] == 0


class TestProfitFactor:
    def test_basic(self):
        # 総利益 300, 総損失 100 → PF = 3.0
        trades = make_trades([100, 200, -100])
        equity = make_equity([INITIAL, INITIAL + 200])
        m = calc_metrics(equity, trades, INITIAL)
        assert abs(m["profit_factor"] - 3.0) < 0.01

    def test_all_wins_returns_sentinel(self):
        # 全勝のとき gross_loss=0 なので上限値(999.999)を返す
        trades = make_trades([100, 200])
        equity = make_equity([INITIAL, INITIAL + 300])
        m = calc_metrics(equity, trades, INITIAL)
        assert m["profit_factor"] == 999.999

    def test_no_trades_is_zero(self):
        equity = make_equity([INITIAL] * 3)
        m = calc_metrics(equity, [], INITIAL)
        assert m["profit_factor"] == 0.0


class TestMaxDrawdown:
    def test_known_drawdown(self):
        # 100 → 120 → 80 → 90
        # 最大DD = (80 - 120) / 120 = -33.33%
        equity = make_equity([100.0, 120.0, 80.0, 90.0])
        m = calc_metrics(equity, [], 100.0)
        assert abs(m["max_drawdown_pct"] - (-33.33)) < 0.1

    def test_monotonically_increasing_no_drawdown(self):
        equity = make_equity([100.0, 110.0, 120.0, 130.0])
        m = calc_metrics(equity, [], 100.0)
        assert m["max_drawdown_pct"] == 0.0

    def test_max_drawdown_is_non_positive(self):
        equity = make_equity([INITIAL, INITIAL * 0.9, INITIAL * 0.95])
        m = calc_metrics(equity, [], INITIAL)
        assert m["max_drawdown_pct"] <= 0.0


class TestSharpeRatio:
    def test_flat_equity_zero_sharpe(self):
        equity = make_equity([INITIAL] * 30)
        m = calc_metrics(equity, [], INITIAL)
        assert m["sharpe_ratio"] == 0.0

    def test_single_bar_returns_empty_metrics(self):
        equity = make_equity([INITIAL])
        m = calc_metrics(equity, [], INITIAL)
        assert m["sharpe_ratio"] == 0.0

    def test_consistently_positive_returns_positive_sharpe(self):
        values = [INITIAL * (1 + 0.001) ** i for i in range(100)]
        equity = make_equity(values)
        m = calc_metrics(equity, [], INITIAL)
        assert m["sharpe_ratio"] > 0.0


class TestEmptyInput:
    def test_empty_series_returns_zeros(self):
        equity = make_equity([])
        m = calc_metrics(equity, [], INITIAL)
        assert m["total_return_pct"] == 0.0
        assert m["n_trades"] == 0
