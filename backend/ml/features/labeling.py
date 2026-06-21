"""triple-barrier ラベリング (spec_02)。

単純な「N本後の上下」ではなく、SL/TP 到達ベースで方向ラベルを決める。
バリア幅はエントリー時点の ATR（絶対価格単位）に基づきボラ適応。

ラベル:
   1 = 上バリア (+k*ATR) に先到達（ロング有利）
  -1 = 下バリア (-k*ATR) に先到達（ショート有利）
   0 = 時間バリア（H 本以内にどちらも未到達）/ 同一バーで両到達（判定不能）

spec_03 の損益評価のため、ラベルだけでなく「ロングで保有した場合の実現リターン」も返す
``triple_barrier_outcome`` を用意する（バリアは対称なのでショートは符号反転で得られる）。
"""
import numpy as np

# 将来バーが不足してラベル未確定であることを示す番兵
UNDETERMINED = None

# 内部スキャン結果の種別
_UPPER = "upper"
_LOWER = "lower"
_BOTH = "both"
_TIMEOUT = "timeout"
_UNDET = "undetermined"


def _scan(
    entry_price: float,
    atr_at_entry: float,
    future_high: np.ndarray,
    future_low: np.ndarray,
    k: float,
    horizon: int,
) -> tuple[str, int]:
    """先に到達したバリアの種別と、その（または最終）バーのインデックスを返す。"""
    upper = entry_price + k * atr_at_entry
    lower = entry_price - k * atr_at_entry
    n = min(horizon, len(future_high))

    for j in range(n):
        up_hit = future_high[j] >= upper
        dn_hit = future_low[j] <= lower
        if up_hit and dn_hit:
            return _BOTH, j
        if up_hit:
            return _UPPER, j
        if dn_hit:
            return _LOWER, j

    if len(future_high) >= horizon:
        return _TIMEOUT, horizon - 1
    return _UNDET, -1


def triple_barrier_label(
    entry_price: float,
    atr_at_entry: float,
    future_high: np.ndarray,
    future_low: np.ndarray,
    k: float,
    horizon: int,
) -> int | None:
    """1サンプル分の triple-barrier ラベルを返す。未確定なら UNDETERMINED(None)。"""
    if atr_at_entry <= 0 or np.isnan(atr_at_entry):
        return UNDETERMINED
    kind, _ = _scan(entry_price, atr_at_entry, future_high, future_low, k, horizon)
    if kind == _UNDET:
        return UNDETERMINED
    return _kind_to_label(kind)


def triple_barrier_outcome(
    entry_price: float,
    atr_at_entry: float,
    future_high: np.ndarray,
    future_low: np.ndarray,
    future_close: np.ndarray,
    k: float,
    horizon: int,
) -> tuple[int, float] | None:
    """(label, ret_long) を返す。ret_long はロング保有時の実現リターン（割合）。

    - 上バリア到達: +k*ATR/entry（TP）
    - 下バリア到達: -k*ATR/entry（SL）
    - 同一バー両到達: ラベル0、リターンは保守的に SL 側 (-k*ATR/entry)
    - 時間切れ: (終値[horizon-1] - entry)/entry
    未確定なら None。
    """
    if atr_at_entry <= 0 or np.isnan(atr_at_entry):
        return UNDETERMINED
    kind, idx = _scan(entry_price, atr_at_entry, future_high, future_low, k, horizon)
    if kind == _UNDET:
        return UNDETERMINED

    barrier_ret = k * atr_at_entry / entry_price
    if kind == _UPPER:
        ret_long = barrier_ret
    elif kind == _LOWER:
        ret_long = -barrier_ret
    elif kind == _BOTH:
        ret_long = -barrier_ret  # 判定不能 → 不利側を仮定（過大評価を避ける）
    else:  # timeout
        ret_long = (future_close[idx] - entry_price) / entry_price

    return _kind_to_label(kind), float(ret_long)


def _kind_to_label(kind: str) -> int:
    if kind == _UPPER:
        return 1
    if kind == _LOWER:
        return -1
    return 0  # both / timeout


def label_distribution(labels: np.ndarray) -> dict:
    """ラベル分布（件数・割合）を返す。学習前の偏り確認用。"""
    total = len(labels)
    out = {"total": total}
    for cls in (-1, 0, 1):
        count = int(np.sum(labels == cls))
        out[cls] = {"count": count, "frac": (count / total if total else 0.0)}
    return out
