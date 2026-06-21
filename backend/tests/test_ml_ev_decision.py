"""EV ベース取引判定（ボラ連動）の単体テスト。"""
import numpy as np
import pandas as pd
import pytest

from ml.ev_decision import barrier_ret, ev_and_side, simulate_ev


def _meta(entry, upper_dist, ret_longs):
    """entry 価格・上バリア距離(価格)・実現リターンから meta を作る。"""
    n = len(ret_longs)
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    entry = np.full(n, entry, dtype=float)
    return pd.DataFrame({
        "entry_price": entry,
        "upper": entry + upper_dist,
        "lower": entry - upper_dist,
        "ret_long": ret_longs,
    }, index=idx)


def _proba(p_down, p_up):
    p_down = np.asarray(p_down, float)
    p_up = np.asarray(p_up, float)
    return np.column_stack([p_down, 1 - p_down - p_up, p_up])


def test_side_follows_prob_difference():
    proba = _proba([0.1, 0.6], [0.7, 0.2])
    _, side = ev_and_side(proba, np.array([0.01, 0.01]), cost=0.0)
    assert list(side) == [1, -1]


def test_ev_is_edge_times_barrier_minus_cost():
    proba = _proba([0.2], [0.6])           # edge=0.4
    ev, _ = ev_and_side(proba, np.array([0.01]), cost=0.001)
    assert ev[0] == pytest.approx(0.4 * 0.01 - 0.001)


def test_volatility_adaptivity_same_confidence_more_trades_when_barrier_wider():
    # 同じ確信度(edge=0.2)でも、バリアが広い(高ボラ)方が EV>0 になり建玉される
    proba = _proba([0.4, 0.4], [0.6, 0.6])   # 両方 edge=0.2
    # サンプル0: 狭いバリア(低ボラ) → EV<0、サンプル1: 広いバリア(高ボラ) → EV>0
    meta = _meta(entry=100.0, upper_dist=np.array([0.0]), ret_longs=[0.0, 0.0])
    meta = meta.iloc[[0, 0]].copy()
    meta["upper"] = [100.0 + 0.02, 100.0 + 0.20]   # b≈0.0002 vs 0.0020
    meta["lower"] = [100.0 - 0.02, 100.0 - 0.20]
    meta["ret_long"] = [0.0002, 0.0020]
    b = barrier_ret(meta)
    ev, _ = ev_and_side(proba, b, cost=0.0001)
    assert ev[0] < 0 < ev[1]   # 低ボラは見送り、高ボラは建玉


def test_simulate_trades_only_positive_ev():
    # edge=0.10(skip) / 0.80(take) / 0.70(take)。b=0.001, cost=0.0005。
    proba = _proba([0.45, 0.1, 0.15], [0.55, 0.9, 0.85])
    meta = _meta(entry=100.0, upper_dist=0.1, ret_longs=[0.001, 0.001, 0.001])
    out = simulate_ev(proba, meta, cost=0.0005)  # EV=[-0.0004, +0.0003, +0.0002]
    assert out["metrics"]["n_trades"] == 2       # edge0.10 のサンプルは EV<0 で除外
    assert list(out["trades"]["direction"]) == [1, 1]


def test_ev_sizing_scales_with_edge():
    proba = _proba([0.4, 0.05], [0.6, 0.95])   # edge=0.2, 0.9
    meta = _meta(entry=100.0, upper_dist=0.1, ret_longs=[0.001, 0.001])
    out = simulate_ev(proba, meta, cost=0.0, sizing="ev")
    sizes = out["trades"]["size"].to_numpy()
    assert sizes[1] > sizes[0]   # 高 EV ほど大きいサイズ


def test_trade_rate_reported():
    proba = _proba([0.5, 0.5], [0.5, 0.5])     # edge=0 → EV<0 全部見送り
    meta = _meta(entry=100.0, upper_dist=0.1, ret_longs=[0.0, 0.0])
    out = simulate_ev(proba, meta, cost=0.0001)
    assert out["trade_rate"] == 0.0
    assert out["metrics"]["n_trades"] == 0
