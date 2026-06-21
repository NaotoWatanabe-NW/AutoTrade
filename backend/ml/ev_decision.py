"""期待値(EV)ベースの取引判定。ボラティリティに自動追従する。

固定しきい値の代わりに、較正済み確率と ATR 連動バリアから期待値を計算して建玉する:
    side = sign(p_up - p_down)
    EV   = |p_up - p_down| * barrier_ret - cost        (barrier_ret = k*ATR/entry)
    EV > ev_margin のとき side 方向に建玉。

これは「EV>0 ⇔ conf > cost/barrier_ret」と等価で、**有効しきい値 cost/barrier_ret が
ボラに連動する**。低ボラ(ATR小→barrier小)では自動的に高い確信度を要求して取引を絞り、
高ボラでは緩める。レジーム切り替え表を持たずにボラ適応を構造的に実現する。
"""
import numpy as np
import pandas as pd

from simulator.metrics import calc_metrics


def barrier_ret(meta: pd.DataFrame) -> np.ndarray:
    """各サンプルのバリア幅（リターン換算 = (upper-entry)/entry = k*ATR/entry）。"""
    return ((meta["upper"] - meta["entry_price"]) / meta["entry_price"]).to_numpy(dtype=float)


def ev_and_side(proba: np.ndarray, b: np.ndarray, cost: float) -> tuple[np.ndarray, np.ndarray]:
    """選択 side とその EV を返す。EV = |p_up-p_down|*b - cost。"""
    edge = proba[:, 2] - proba[:, 0]  # p_up - p_down
    side = np.where(edge >= 0, 1, -1).astype(int)
    ev = np.abs(edge) * b - cost
    return ev, side


def simulate_ev(
    proba: np.ndarray,
    meta: pd.DataFrame,
    *,
    cost: float,
    ev_margin: float = 0.0,
    sizing: str = "fixed",
    capital: float = 1.0,
    size_cap: float = 3.0,
) -> dict:
    """EV>ev_margin のサンプルだけ建玉してシミュレートする。

    sizing="fixed" は等サイズ、"ev" は EV に比例（中央値で正規化, size_cap で上限）。
    返り値: {"metrics", "equity", "trades", "n_eval", "trade_rate"}。
    """
    b = barrier_ret(meta)
    ev, side = ev_and_side(proba, b, cost)
    ret_long = meta["ret_long"].to_numpy(dtype=float)
    times = meta.index
    take = ev > ev_margin

    sizes = _sizes(ev, take, sizing, size_cap)

    rows: list[dict] = []
    for i in range(len(meta)):
        if not take[i]:
            continue
        d = int(side[i])
        rows.append({
            "time": times[i],
            "direction": d,
            "ev": float(ev[i]),
            "size": float(sizes[i]),
            "ret_long": float(ret_long[i]),
            "pnl": capital * sizes[i] * (d * ret_long[i] - cost),
        })

    trade_rate = float(take.mean())
    if not rows:
        empty = pd.DataFrame(columns=["direction", "ev", "size", "ret_long", "pnl", "equity"])
        empty.index = pd.DatetimeIndex([], name="time")
        return {"metrics": _no_trade_metrics(), "equity": pd.Series(dtype=float),
                "trades": empty, "n_eval": len(meta), "trade_rate": trade_rate}

    trades = pd.DataFrame(rows).set_index("time")
    trades["equity"] = trades["pnl"].cumsum() + capital
    equity = trades["equity"].copy()
    metrics = calc_metrics(equity, [{"pnl": p} for p in trades["pnl"]], capital)
    return {"metrics": metrics, "equity": equity, "trades": trades,
            "n_eval": len(meta), "trade_rate": trade_rate}


def _sizes(ev: np.ndarray, take: np.ndarray, sizing: str, size_cap: float) -> np.ndarray:
    if sizing == "fixed":
        return np.ones_like(ev)
    if sizing == "ev":
        ref = np.median(ev[take]) if take.any() else 1.0
        if ref <= 0:
            ref = np.mean(ev[take]) if take.any() else 1.0
        s = np.clip(ev / ref, 0.0, size_cap) if ref > 0 else np.ones_like(ev)
        return s
    raise ValueError(f"unknown sizing: {sizing}")


def _no_trade_metrics() -> dict:
    return {
        "total_return_pct": 0.0, "sharpe_ratio": 0.0, "max_drawdown_pct": 0.0,
        "n_trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0,
    }
