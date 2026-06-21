"""MetaTrader5 からローソク足を取得する薄いラッパー (spec_05)。

oanda_client と同一インターフェース（fetch_rates / parse_rates）を提供し、
リポジトリの fetcher を差し替えるだけでデータソースを切り替えられるようにする。

プラットフォーム注意:
- ``MetaTrader5`` は Windows 専用。Linux では import 不可のため、import は遅延 + ガード。
- Linux ではこのモジュールの純粋関数（parse_rates）とシンボル変換のみテスト可能。
  実 IPC（fetch_rates）は Windows もしくは Wine ブリッジ + 口座で後日検証する。
"""
from datetime import datetime, timezone

import pandas as pd

from ml.config import (
    GRANULARITY_SECONDS,
    MT5_LOGIN,
    MT5_PASSWORD,
    MT5_SERVER,
    MT5_SYMBOL_SUFFIX,
    OHLCV_COLUMNS,
)

# OANDA 形式 granularity → MT5 タイムフレーム属性名（遅延解決）
_GRANULARITY_TO_MT5_ATTR = {"M5": "TIMEFRAME_M5", "M15": "TIMEFRAME_M15", "H1": "TIMEFRAME_H1"}


def to_mt5_symbol(pair: str) -> str:
    """OANDA 形式 'USD_JPY' を MT5 シンボル 'USDJPY'(+接尾辞) に変換する。"""
    return pair.replace("_", "") + MT5_SYMBOL_SUFFIX


def parse_rates(rates) -> pd.DataFrame:
    """MT5 copy_rates_* の戻り（構造化配列）を OHLCV(UTC index) に変換する純粋関数。

    MT5 のフィールド: time(epoch秒), open, high, low, close, tick_volume, spread, real_volume。
    Volume は tick_volume を採用。time はサーバー時刻のエポック秒だが UTC として解釈する。
    """
    if rates is None or len(rates) == 0:
        return _empty_ohlcv()

    df = pd.DataFrame(rates)
    df = df.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "tick_volume": "Volume",
        }
    )
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.set_index("time").sort_index()
    df.index.name = None
    df = df[~df.index.duplicated(keep="last")]
    for col in OHLCV_COLUMNS:
        df[col] = df[col].astype(float)
    return df[OHLCV_COLUMNS]


def fetch_rates(
    pair: str,
    granularity: str,
    start: datetime,
    end: datetime,
) -> pd.DataFrame:
    """MT5 から [start, end) のローソクを取得する。oanda_client.fetch_candles と同一シグネチャ。

    Windows + MT5 ターミナル + 口座が前提。Linux/未インストール時は RuntimeError。
    """
    if granularity not in _GRANULARITY_TO_MT5_ATTR:
        raise ValueError(
            f"Unsupported granularity: {granularity}. "
            f"Choose from {list(_GRANULARITY_TO_MT5_ATTR)}"
        )
    start = _to_utc(start)
    end = _to_utc(end)
    if start >= end:
        return _empty_ohlcv()

    mt5 = _import_mt5()
    _ensure_initialized(mt5)

    timeframe = getattr(mt5, _GRANULARITY_TO_MT5_ATTR[granularity])
    symbol = to_mt5_symbol(pair)
    rates = mt5.copy_rates_range(symbol, timeframe, start, end)
    if rates is None:
        raise RuntimeError(
            f"MT5 copy_rates_range が None を返しました (symbol={symbol})。"
            f"last_error={mt5.last_error()}"
        )
    df = parse_rates(rates)
    return df[(df.index >= start) & (df.index < end)]


def _import_mt5():
    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "MetaTrader5 パッケージが利用できません。MT5 は Windows 専用です。"
            "Windows もしくは Wine ブリッジ環境で実行してください。"
        ) from e
    return mt5


def _ensure_initialized(mt5) -> None:
    if not MT5_LOGIN or not MT5_PASSWORD or not MT5_SERVER:
        raise RuntimeError(
            "MT5 認証情報が未設定です。.env に MT5_LOGIN/MT5_PASSWORD/MT5_SERVER を設定してください。"
        )
    ok = mt5.initialize(login=int(MT5_LOGIN), password=MT5_PASSWORD, server=MT5_SERVER)
    if not ok:
        raise RuntimeError(f"MT5 initialize に失敗しました。last_error={mt5.last_error()}")


def _empty_ohlcv() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC")
    return pd.DataFrame({c: pd.Series(dtype=float) for c in OHLCV_COLUMNS}, index=idx)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
