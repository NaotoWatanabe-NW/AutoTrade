"""指標 → 因果的正規化で特徴量 DataFrame を作る (spec_02)。

リーク防止の要点:
- 絶対価格そのものは特徴量にしない。すべてリターン・比率・正規化済み量に変換する。
- 正規化は *ローリング z-score*（直近 norm_window 本の平均・標準偏差）。
  各時刻 t の統計は t 以前のみから算出されるため因果的でリークしない。
  → 全期間統計を使う標準化は禁止（未来情報のリーク）。
"""
import numpy as np
import pandas as pd

from ml.features import indicators

# baseline(enriched=False) で z-score する非有界量
_BASE_ZSCORE_COLS = ["log_return", "atr_pct", "ma_dev_fast", "ma_dev_slow", "boll_pos"]
# enriched で追加される非有界量
_ENRICHED_ZSCORE_COLS = ["mom_3", "mom_6", "mom_12", "rvol", "macd_hist", "boll_bw"]


def build_features(
    df: pd.DataFrame,
    *,
    enriched: bool = True,
    crypto: bool = False,
    norm_window: int = 100,
    atr_period: int = 14,
    rsi_period: int = 14,
    rsi_slow_period: int = 28,
    ma_fast: int = 20,
    ma_slow: int = 50,
    boll_window: int = 20,
    boll_std: float = 2.0,
    rvol_window: int = 20,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    mom_horizons: tuple[int, ...] = (3, 6, 12),
) -> pd.DataFrame:
    """OHLCV から特徴量 DataFrame を返す。index は入力と同一。

    enriched=False で初期版(10特徴: 基本6+時刻4)、True で拡充版(20特徴)。
    先頭の指標/正規化ウィンドウが満たない行は NaN を含む（dataset 側で除外される想定）。
    すべて因果的・無次元（絶対価格は不使用）。
    """
    close = df["Close"]
    feat = pd.DataFrame(index=df.index)

    # 基本特徴（baseline）
    feat["log_return"] = indicators.log_return(close)
    feat["ma_dev_fast"] = indicators.ma_deviation(close, ma_fast)
    feat["ma_dev_slow"] = indicators.ma_deviation(close, ma_slow)
    feat["atr_pct"] = indicators.atr(df, atr_period) / close  # 絶対 ATR は使わず相対化
    feat["rsi"] = indicators.rsi(close, rsi_period)
    feat["boll_pos"] = indicators.bollinger_position(close, boll_window, boll_std)

    zscore_cols = list(_BASE_ZSCORE_COLS)

    if enriched:
        for h in mom_horizons:
            feat[f"mom_{h}"] = np.log(close / close.shift(h))
        feat["macd_hist"] = indicators.macd_hist(close, macd_fast, macd_slow, macd_signal)
        feat["rvol"] = indicators.realized_vol(close, rvol_window)
        feat["boll_bw"] = indicators.bollinger_bandwidth(close, boll_window, boll_std)
        feat["rsi_slow"] = indicators.rsi(close, rsi_slow_period)
        zscore_cols += _ENRICHED_ZSCORE_COLS

    # クリプト固有（価格に無い方向情報）。列が在るときだけ追加し、FXパスには影響しない。
    if crypto and {"TakerBuyBase", "Volume"}.issubset(df.columns):
        ratio = df["TakerBuyBase"] / df["Volume"].replace(0, np.nan)
        feat["taker_imb"] = (ratio - 0.5).fillna(0.0)  # 有界 [-0.5,0.5]: テイカー買い偏り
    if crypto and "Funding" in df.columns:
        feat["funding"] = df["Funding"].fillna(0.0)    # ポジショニング偏り
        zscore_cols.append("funding")

    # 非有界量をローリング z-score 化（因果的）
    for col in zscore_cols:
        feat[col] = _rolling_zscore(feat[col], norm_window)

    # 有界量はスケールのみ（追加の統計推定は不要・リークの余地なし）
    feat["rsi"] = (feat["rsi"] - 50.0) / 50.0  # おおむね [-1, 1]
    if enriched:
        feat["rsi_slow"] = (feat["rsi_slow"] - 50.0) / 50.0

    # 時刻特徴（sin/cos、有界）。enriched ではローソク足形状（有界）も追加。
    extras = [feat]
    if enriched:
        extras.append(indicators.candle_shape(df))
    extras.append(indicators.time_features(df.index))
    return pd.concat(extras, axis=1)


def _rolling_zscore(s: pd.Series, window: int) -> pd.Series:
    """因果的ローリング z-score。直近 window 本（現在を含む）の統計で標準化する。

    現在値 x_t は時刻 t で観測済みのため、自身を含めてもリークではない。
    std=0（無変動）区間は 0 を返す。
    """
    mean = s.rolling(window, min_periods=window).mean()
    std = s.rolling(window, min_periods=window).std()
    z = (s - mean) / std
    z = z.where(std > 0, 0.0)        # 無変動区間(std=0)は 0
    z = z.where(mean.notna(), np.nan)  # 履歴不足は NaN（dataset で除外）
    return z
