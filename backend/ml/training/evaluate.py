"""予測 → 約定シミュレーション → 損益指標 (spec_03)。

モデルの3値確率出力をしきい値でエントリー判定し、spec_02 の meta（エントリー価格・
実現リターン）で損益を計算する。スプレッド・スリッページを必ず計上する（これが無いと
過大評価になる）。指標は既存 simulator/metrics.calc_metrics を流用する。
"""
import numpy as np
import pandas as pd

from simulator.metrics import calc_metrics
from ml.model_protocol import CLASSES

# 往復コスト（スプレッド+スリッページ）の既定値。価格に対する割合。
# 例: USD/JPY ~150 で約 1pip(0.01) 強 ≒ 1e-4。実際の口座条件で要調整。
DEFAULT_COST = 1e-4


def simulate_trades(
    proba: np.ndarray,
    meta: pd.DataFrame,
    *,
    threshold: float,
    cost: float = DEFAULT_COST,
    capital: float = 1.0,
) -> dict:
    """確率予測とメタ情報から損益指標を返す。

    エントリー規則: argmax クラスが ±1 かつ確信度(max proba) >= threshold のとき建玉。
    ロング pnl = (+ret_long - cost)、ショート pnl = (-ret_long - cost)。バリアは対称。
    """
    pnls, _trades, trade_times = _entries(proba, meta, threshold, cost, capital)
    if not _trades:
        return _no_trade_metrics()
    equity = pd.Series(np.cumsum(pnls) + capital, index=pd.DatetimeIndex(trade_times))
    return calc_metrics(equity, _trades, capital)


def simulate_trades_detailed(
    proba: np.ndarray,
    meta: pd.DataFrame,
    *,
    threshold: float,
    cost: float = DEFAULT_COST,
    capital: float = 1.0,
) -> dict:
    """simulate_trades と同じ約定規則で、指標に加えてエクイティ曲線と建玉ログも返す。

    返り値: {"metrics": dict, "equity": pd.Series, "trades": pd.DataFrame}。
    equity は約定時刻 index の累積資産曲線、trades は1約定1行（方向・確信度・pnl 等）。
    """
    classes = np.asarray(CLASSES)
    pred_cls = classes[proba.argmax(axis=1)]
    confidence = proba.max(axis=1)
    ret_long = meta["ret_long"].to_numpy(dtype=float)
    times = meta.index

    rows: list[dict] = []
    for i in range(len(meta)):
        direction = int(pred_cls[i])
        if direction == 0 or confidence[i] < threshold:
            continue
        ret = direction * ret_long[i] - cost
        rows.append({
            "time": times[i],
            "direction": direction,
            "confidence": float(confidence[i]),
            "ret_long": float(ret_long[i]),
            "pnl": capital * ret,
        })

    if not rows:
        empty = pd.DataFrame(columns=["direction", "confidence", "ret_long", "pnl", "equity"])
        empty.index = pd.DatetimeIndex([], name="time")
        return {"metrics": _no_trade_metrics(), "equity": pd.Series(dtype=float), "trades": empty}

    trades = pd.DataFrame(rows).set_index("time")
    trades["equity"] = trades["pnl"].cumsum() + capital
    equity = trades["equity"].copy()
    metrics = calc_metrics(equity, [{"pnl": p} for p in trades["pnl"]], capital)
    return {"metrics": metrics, "equity": equity, "trades": trades}


def _entries(proba, meta, threshold, cost, capital):
    """約定規則を適用し (pnls, trades, trade_times) を返す共有ヘルパー。"""
    if len(proba) != len(meta):
        raise ValueError("proba と meta の長さが一致しません")
    classes = np.asarray(CLASSES)
    pred_cls = classes[proba.argmax(axis=1)]
    confidence = proba.max(axis=1)
    ret_long = meta["ret_long"].to_numpy(dtype=float)
    times = meta.index

    pnls: list[float] = []
    trades: list[dict] = []
    trade_times: list = []
    for i in range(len(meta)):
        direction = int(pred_cls[i])
        if direction == 0 or confidence[i] < threshold:
            continue
        pnl = capital * (direction * ret_long[i] - cost)
        pnls.append(pnl)
        trades.append({"pnl": pnl})
        trade_times.append(times[i])
    return pnls, trades, trade_times


def _no_trade_metrics() -> dict:
    return {
        "total_return_pct": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown_pct": 0.0,
        "n_trades": 0,
        "win_rate_pct": 0.0,
        "profit_factor": 0.0,
    }
