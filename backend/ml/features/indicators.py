"""テクニカル指標 (spec_02)。

既存 simulator の実装と式を揃える:
- ATR: TR の単純移動平均 (backtest_engine._calc_atr と同一)
- RSI: EWM(com=period-1) ベース (strategy/rsi.py と同一)
- Bollinger: rolling mean / std (strategy/bollinger.py と同一)

すべて *因果的*（各時刻 t の値は t 以前のデータのみから決まる）。
"""
import numpy as np
import pandas as pd


def log_return(close: pd.Series) -> pd.Series:
    """対数リターン log(close_t / close_{t-1})。価格スケール非依存。"""
    return np.log(close / close.shift(1))


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range（絶対価格単位）。backtest_engine._calc_atr と同一式。

    バリア幅算出に使うため絶対値で返す。特徴量には atr/close（相対化）を使うこと。
    """
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI。strategy/rsi.py と同一式（EWM, NaN→50 中立）。"""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(com=period - 1, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(com=period - 1, adjust=False).mean()
    rs = gain / loss
    return (100 - (100 / (1 + rs))).fillna(50.0)


def ma_deviation(close: pd.Series, period: int) -> pd.Series:
    """単純移動平均からの乖離率 (close - SMA) / SMA。トレンド位置。"""
    sma = close.rolling(period).mean()
    return (close - sma) / sma


def bollinger_position(close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    """ボリンジャーバンド内の相対位置 (close - mid) / (num_std * std)。

    ±1 付近でバンド端、0 で中央。strategy/bollinger.py と同じ mid/std を使用。
    """
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    return (close - mid) / (num_std * std)


def ema(series: pd.Series, span: int) -> pd.Series:
    """指数移動平均（因果的）。"""
    return series.ewm(span=span, adjust=False).mean()


def macd_hist(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    """MACD ヒストグラム（close で正規化）。トレンドの加速/減速。"""
    macd = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd, signal)
    return (macd - signal_line) / close


def realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    """対数リターンのローリング標準偏差（ボラティリティ・レジーム）。"""
    return log_return(close).rolling(window).std()


def bollinger_bandwidth(close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    """ボリンジャーバンド幅 (upper-lower)/mid。スクイーズ/拡大の検出。"""
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    return (2 * num_std * std) / mid


def candle_shape(df: pd.DataFrame) -> pd.DataFrame:
    """ローソク足の形状（プライスアクション、いずれも有界）。

    body: 実体方向と大きさ [-1,1]、upper/lower wick: ヒゲ比率 [0,1]。
    """
    rng = (df["High"] - df["Low"]).where(lambda r: r > 0, np.nan)
    body = ((df["Close"] - df["Open"]) / rng).fillna(0.0)
    upper = ((df["High"] - df[["Open", "Close"]].max(axis=1)) / rng).fillna(0.0)
    lower = ((df[["Open", "Close"]].min(axis=1) - df["Low"]) / rng).fillna(0.0)
    return pd.DataFrame(
        {
            "body_ratio": body.astype(float),
            "upper_wick": upper.astype(float),
            "lower_wick": lower.astype(float),
        },
        index=df.index,
    )


def time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """時刻のセッション性を sin/cos で周期エンコードする（hour, day_of_week）。

    index は tz-aware を想定（UTC）。値は [-1, 1] に収まるため追加正規化は不要。
    """
    hour = index.hour + index.minute / 60.0
    dow = index.dayofweek.to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2 * np.pi * hour / 24.0),
            "dow_sin": np.sin(2 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2 * np.pi * dow / 7.0),
        },
        index=index,
    )
