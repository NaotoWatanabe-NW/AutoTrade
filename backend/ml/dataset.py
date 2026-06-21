"""マルチスケール学習データセットの組み立て (spec_02)。

各サンプルの時刻規約（リーク防止の中核。1つの規約に統一する）:
- アンカー時刻 t = エントリーする M5 バーの開始時刻。エントリー価格 = Open[t]。
- M5 特徴量: index < t のバー（t より厳密に前＝完成済み）の直近 window["M5"] 本。
  → バー t 自身の OHLC（High/Low/Close は t+5分まで未確定）は特徴量に使わない。
- 上位足特徴量 (M15/H1): close 時刻 < t のバーの直近 window[tf] 本。
  → spec_01 alignment と同じく「close == t は未確定扱い」で厳密に除外。
- エントリー時 ATR（絶対価格）: index < t の最終 M5 バーの ATR。バリア幅算出に使う。
- ラベル: index >= t（エントリーバー含む）の M5 High/Low に triple-barrier を適用。

出力 X は時間足別テンソルの dict。後段モデルが時間足別エンコーダーに入力できる形。
"""
import numpy as np
import pandas as pd

from ml.config import GRANULARITY_SECONDS
from ml.features import indicators
from ml.features.feature_builder import build_features
from ml.features.labeling import triple_barrier_outcome


def build_dataset(
    per_tf_ohlcv: dict[str, pd.DataFrame],
    window: dict[str, int],
    label_params: dict,
    *,
    base: str = "M5",
    feature_kwargs: dict | None = None,
    stride: int = 1,
) -> tuple[dict[str, np.ndarray], np.ndarray, pd.DataFrame]:
    """per_tf_ohlcv (例 {"M5":df,"M15":df,"H1":df}) から (X, y, meta) を返す。

    base: 基準時間足のキー（既定 "M5"）。エントリー/ラベルの時間軸になる。
    window: 各時間足のウィンドウ本数。base を必ず含むこと。
    label_params: {"k": バリア幅 ATR 倍率, "H": 最大保有バー数}。
    stride: 基準足のアンカーを stride 本ごとに間引く（既定 1=全バー）。
        >1 で triple-barrier の重複ラベル（自己相関）を減らしつつサンプル数を圧縮し、
        M5 のように本数が膨大な場合の HPO を実用的な時間に収める。
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")
    feature_kwargs = feature_kwargs or {}
    if base not in per_tf_ohlcv:
        raise ValueError(f"per_tf_ohlcv must contain base granularity '{base}'")

    feats = {tf: build_features(df, **feature_kwargs) for tf, df in per_tf_ohlcv.items()}
    tf_values = {tf: f.to_numpy(dtype=float) for tf, f in feats.items()}

    # 上位足: close 時刻 (= 開始 + step) の int64 ns 配列で厳密 < t を二分探索
    higher_tfs = [tf for tf in per_tf_ohlcv if tf != base]
    close_i8 = {
        tf: (feats[tf].index + pd.Timedelta(seconds=GRANULARITY_SECONDS[tf])).asi8
        for tf in higher_tfs
    }

    m5 = per_tf_ohlcv[base]
    m5_times = m5.index
    m5_open = m5["Open"].to_numpy(dtype=float)
    m5_high = m5["High"].to_numpy(dtype=float)
    m5_low = m5["Low"].to_numpy(dtype=float)
    m5_close = m5["Close"].to_numpy(dtype=float)
    abs_atr = indicators.atr(m5, feature_kwargs.get("atr_period", 14)).to_numpy(dtype=float)

    k = label_params["k"]
    horizon = label_params["H"]
    w_m5 = window[base]

    x_lists: dict[str, list] = {tf: [] for tf in per_tf_ohlcv}
    y_list: list[int] = []
    meta_rows: list[dict] = []

    for p in range(len(m5_times)):
        # アンカー間引き（stride>1）。基準足の位置 p を stride 本ごとに採用する。
        if stride > 1 and p % stride != 0:
            continue
        t = m5_times[p]

        # 基準足ウィンドウ: index < t の直近 w_m5 本（= 位置 [p-w_m5 : p]）
        m5_lo = p - w_m5
        if m5_lo < 0:
            continue
        m5_win = tf_values[base][m5_lo:p]
        if np.isnan(m5_win).any():
            continue

        # 上位足ウィンドウ: close < t の直近 window[tf] 本
        higher_wins = {}
        ok = True
        for tf in higher_tfs:
            cnt = int(np.searchsorted(close_i8[tf], t.value, side="left"))  # close < t の本数
            lo = cnt - window[tf]
            if lo < 0:
                ok = False
                break
            win = tf_values[tf][lo:cnt]
            if np.isnan(win).any():
                ok = False
                break
            higher_wins[tf] = win
        if not ok:
            continue

        # エントリー時 ATR（index < t の最終 M5 バー = 位置 p-1）
        atr_at_entry = abs_atr[p - 1]
        if np.isnan(atr_at_entry) or atr_at_entry <= 0:
            continue

        entry_price = m5_open[p]
        outcome = triple_barrier_outcome(
            entry_price, atr_at_entry, m5_high[p:], m5_low[p:], m5_close[p:], k, horizon
        )
        if outcome is None:  # 将来バー不足の末尾サンプル → 除外
            continue
        label, ret_long = outcome

        x_lists[base].append(m5_win)
        for tf, win in higher_wins.items():
            x_lists[tf].append(win)
        y_list.append(label)
        meta_rows.append(
            {
                "time": t,
                "entry_price": entry_price,
                "atr": atr_at_entry,
                "upper": entry_price + k * atr_at_entry,
                "lower": entry_price - k * atr_at_entry,
                "label": label,
                "ret_long": ret_long,
            }
        )

    x = {tf: np.asarray(v, dtype=float) for tf, v in x_lists.items() if v}
    y = np.asarray(y_list, dtype=int)
    meta = (
        pd.DataFrame(meta_rows).set_index("time")
        if meta_rows
        else pd.DataFrame(columns=["entry_price", "atr", "upper", "lower", "label", "ret_long"])
    )
    return x, y, meta


def feature_names(feature_kwargs: dict | None = None) -> list[str]:
    """build_features が生成する特徴量カラム名（列順の参照用）。"""
    idx = pd.date_range("2024-01-01", periods=1, freq="5min", tz="UTC")
    dummy = pd.DataFrame(
        {c: 1.0 for c in ["Open", "High", "Low", "Close", "Volume"]}, index=idx
    )
    return list(build_features(dummy, **(feature_kwargs or {})).columns)
