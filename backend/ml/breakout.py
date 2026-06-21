"""ボラ拡大ゲート付きブレイクアウト戦略の検証。

方向は予測しない: Donchian チャネルのブレイク方向に反応して建玉する（long-vol）。
予測ボラが高い局面に限定すると、低ボラのダマシ/コスト負けを避けて黒字化するか検証する。

損益は既存の triple-barrier（±k*ATR, H本時間切れ）で実現リターンを評価し、コストを計上。
ショートは対称バリアのため ret_long の符号反転。
"""
import numpy as np
import pandas as pd

from ml.features import indicators
from ml.features.labeling import triple_barrier_outcome
from ml.training.evaluate import DEFAULT_COST


def donchian_signals(df: pd.DataFrame, lookback: int) -> pd.Series:
    """各バーのブレイク方向 (+1上抜け / -1下抜け / 0なし)。直前チャネル(<t)で因果的に判定。"""
    upper = df["High"].rolling(lookback).max().shift(1)  # High[t-L..t-1]
    lower = df["Low"].rolling(lookback).min().shift(1)
    close = df["Close"]
    side = pd.Series(0, index=df.index, dtype=int)
    side[close > upper] = 1
    side[(close < lower) & (close <= upper)] = -1
    return side


def breakout_trades(
    df: pd.DataFrame, *, lookback: int = 48, k: float = 2.0, horizon: int = 24,
    atr_period: int = 14, cost: float = DEFAULT_COST,
) -> pd.DataFrame:
    """ブレイク各イベントの実現損益を返す（time index, 列: pos/side/pnl）。

    エントリー=ブレイク足の終値、保有は次足以降の triple-barrier(±k*ATR, H本)。
    pnl = side*ret_long - cost。
    """
    side = donchian_signals(df, lookback).to_numpy()
    atr = indicators.atr(df, atr_period).to_numpy()
    high, low, close = df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    times = df.index

    rows: list[dict] = []
    for p in np.flatnonzero(side != 0):
        if p + 1 >= len(df):
            continue
        a = atr[p]
        if not np.isfinite(a) or a <= 0:
            continue
        out = triple_barrier_outcome(close[p], a, high[p + 1:], low[p + 1:], close[p + 1:], k, horizon)
        if out is None:
            continue
        _, ret_long = out
        s = int(side[p])
        rows.append({"time": times[p], "pos": p, "side": s, "pnl": s * ret_long - cost})

    if not rows:
        return pd.DataFrame(columns=["pos", "side", "pnl"]).set_index(pd.DatetimeIndex([], name="time"))
    return pd.DataFrame(rows).set_index("time")


def _metrics(pnls: np.ndarray) -> dict:
    """簡易損益指標（PF/勝率/累積リターン/取引数）。"""
    n = len(pnls)
    if n == 0:
        return {"pf": 0.0, "win": 0.0, "ret": 0.0, "n": 0}
    wins = pnls[pnls > 0].sum()
    loss = -pnls[pnls <= 0].sum()
    pf = wins / loss if loss > 0 else float("inf")
    return {"pf": float(pf), "win": float((pnls > 0).mean() * 100),
            "ret": float(pnls.sum() * 100), "n": n}


def run_vol_gated_breakout(
    *, pair: str = "USD_JPY", lookback: int = 48, k: float = 2.0, horizon: int = 24,
    vol_horizon: int = 12, gate_pct: float = 0.6, cost: float = DEFAULT_COST,
    days: int | None = None, n_splits: int = 6,
) -> dict:
    """ブレイクアウトを「無ゲート vs ML予測ボラゲート」で walk-forward 比較する。

    各 fold: ボラ予測HGBを過去バーで学習→イベント時点の予測ボラを算出。
    ゲートしきい値は学習期の予測ボラ分位(gate_pct)で決め（lookahead防止）、
    予測ボラ>=しきい値のブレイクのみ採用。
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from ml.data.histdata_client import load_histdata_multiscale
    from ml.volatility import build_vol_features, forward_realized_vol

    print(f"[1/3] {pair} M5 (days={days or 'all'}) 取得 + ブレイク検出 "
          f"(L={lookback}, k={k}, H={horizon}) ...")
    m5 = load_histdata_multiscale(pair, ("M5",), days=days)["M5"]
    trades = breakout_trades(m5, lookback=lookback, k=k, horizon=horizon, cost=cost)
    print(f"    ブレイク総数={len(trades)}  期間 {m5.index[0].date()}〜{m5.index[-1].date()}")

    print("[2/3] ボラ予測特徴量 + 将来RV 構築 ...")
    feats = build_vol_features(m5["Close"], m5.index)
    yvol = np.log(forward_realized_vol(m5["Close"], vol_horizon))
    Xv = feats.to_numpy()
    valid = np.isfinite(Xv).all(axis=1) & np.isfinite(yvol.to_numpy())
    ev_pos = trades["pos"].to_numpy()

    print(f"[3/3] walk-forward {n_splits} folds: 予測ボラでゲート判定 ...")
    order = np.argsort(ev_pos)
    folds = np.array_split(order, n_splits)
    ungated_all, gated_all = [], []
    rows = []
    first = True
    for i, fold in enumerate(folds, 1):
        if first:  # 最初のブロックは学習データ確保のためスキップ
            first = False
            continue
        b_start = ev_pos[fold].min()
        train_mask = valid & (np.arange(len(m5)) < b_start)
        tr_idx = np.flatnonzero(train_mask)[::24]  # 間引いて高速化
        if len(tr_idx) < 500:
            continue
        model = HistGradientBoostingRegressor(max_depth=3, max_iter=300, learning_rate=0.05, l2_regularization=1.0)
        model.fit(Xv[tr_idx], yvol.to_numpy()[tr_idx])
        thr = np.quantile(model.predict(Xv[tr_idx]), gate_pct)

        ep = ev_pos[fold]
        feasible = np.isfinite(Xv[ep]).all(axis=1)
        ep_ok = ep[feasible]
        fold_ok = fold[feasible]
        pred = model.predict(Xv[ep_ok])
        pnls = trades["pnl"].to_numpy()[fold_ok]
        keep = pred >= thr

        un = _metrics(pnls)
        ga = _metrics(pnls[keep])
        ungated_all.append(pnls)
        gated_all.append(pnls[keep])
        rows.append((i, un, ga))
        print(f"    fold{i}: 無ゲート PF{un['pf']:.2f}/{un['ret']:+.1f}%/{un['n']}件  "
              f"| ボラゲート PF{ga['pf']:.2f}/{ga['ret']:+.1f}%/{ga['n']}件")

    ung = np.concatenate(ungated_all) if ungated_all else np.array([])
    gat = np.concatenate(gated_all) if gated_all else np.array([])
    UN, GA = _metrics(ung), _metrics(gat)
    print(f"\n=== ボラ拡大ゲート付きブレイクアウト (L={lookback}, k={k}, H={horizon}, "
          f"gate=上位{int((1-gate_pct)*100)}%, cost={cost:.5f}) ===")
    print(f"    無ゲート    : PF={UN['pf']:.3f}  勝率={UN['win']:.1f}%  合計={UN['ret']:+.1f}%  取引={UN['n']}")
    print(f"    ボラゲート  : PF={GA['pf']:.3f}  勝率={GA['win']:.1f}%  合計={GA['ret']:+.1f}%  取引={GA['n']}")
    pos_folds = sum(1 for _, _, g in rows if g["ret"] > 0)
    print(f"    黒字fold(ゲート)= {pos_folds}/{len(rows)}")
    print("    判定: ゲートで PF が 1 を超え・無ゲートより明確改善なら「ボラ予測→ブレイク選別」が有効。")
    return {"ungated": UN, "gated": GA, "folds": rows}
