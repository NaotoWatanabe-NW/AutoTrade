"""OANDA v20 からローソク足を取得する薄いラッパー (spec_01)。

設計方針:
- HTTP I/O を行う ``fetch_candles`` と、純粋関数の ``parse_candles`` を分離する。
  パースは口座なしでもテスト可能にし、I/O 部分のみ実口座に依存させる。
- 価格は mid（bid/ask 中値）を使用。未確定足 (complete=False) は除外しリークを防ぐ。
- index は UTC aware。OANDA のローソク ``time`` はバー開始時刻。
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

from ml.config import (
    GRANULARITY_SECONDS,
    OANDA_API_KEY,
    OANDA_ENVIRONMENT,
    OANDA_MAX_COUNT,
    OHLCV_COLUMNS,
)


def parse_candles(raw_candles: list[dict]) -> pd.DataFrame:
    """OANDA candles JSON のリストを OHLCV DataFrame (UTC index) に変換する。

    未確定足 (complete=False) は除外する。空なら空 DataFrame を返す。
    """
    rows = []
    for c in raw_candles:
        if not c.get("complete", False):
            continue
        mid = c["mid"]
        rows.append(
            {
                "time": c["time"],
                "Open": float(mid["o"]),
                "High": float(mid["h"]),
                "Low": float(mid["l"]),
                "Close": float(mid["c"]),
                "Volume": float(c.get("volume", 0)),
            }
        )

    if not rows:
        return _empty_ohlcv()

    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time").sort_index()
    df.index.name = None
    df = df[~df.index.duplicated(keep="last")]
    return df[OHLCV_COLUMNS]


def _empty_ohlcv() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC")
    return pd.DataFrame({c: pd.Series(dtype=float) for c in OHLCV_COLUMNS}, index=idx)


def _make_api():
    """OANDA API クライアントを生成する。認証情報が無ければ明示エラー。"""
    if not OANDA_API_KEY:
        raise RuntimeError(
            "OANDA_API_KEY が未設定です。口座開設後に .env へ設定してください。"
            "（口座なしの間は parse_candles / リポジトリのキャッシュのみ利用可能）"
        )
    from oandapyV20 import API

    return API(access_token=OANDA_API_KEY, environment=OANDA_ENVIRONMENT)


def fetch_candles(
    pair: str,
    granularity: str,
    start: datetime,
    end: datetime,
) -> pd.DataFrame:
    """OANDA から [start, end) のローソクを取得する。

    OANDA の 1リクエスト上限 (OANDA_MAX_COUNT 本) を超える範囲は内部でページングする。
    start / end は tz-aware（UTC 推奨）であること。
    """
    if granularity not in GRANULARITY_SECONDS:
        raise ValueError(
            f"Unsupported granularity: {granularity}. "
            f"Choose from {list(GRANULARITY_SECONDS)}"
        )
    start = _to_utc(start)
    end = _to_utc(end)
    if start >= end:
        return _empty_ohlcv()

    from oandapyV20.endpoints.instruments import InstrumentsCandles

    api = _make_api()
    step = timedelta(seconds=GRANULARITY_SECONDS[granularity])
    frames: list[pd.DataFrame] = []
    cursor = start

    while cursor < end:
        params = {
            "granularity": granularity,
            "price": "M",  # mid
            "from": cursor.isoformat().replace("+00:00", "Z"),
            "count": OANDA_MAX_COUNT,
        }
        req = InstrumentsCandles(instrument=pair, params=params)
        api.request(req)
        candles = req.response.get("candles", [])
        if not candles:
            break

        frames.append(parse_candles(candles))

        # ページング用カーソルは「完全性に関係なく」最後のローソク時刻の次へ進める
        last_open = pd.to_datetime(candles[-1]["time"], utc=True).to_pydatetime()
        next_cursor = last_open + step
        if next_cursor <= cursor:  # 前進しない場合は無限ループ防止で打ち切り
            break
        cursor = next_cursor

        if len(candles) < OANDA_MAX_COUNT:
            break  # これ以上のデータは無い

    if not frames:
        return _empty_ohlcv()

    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[(df.index >= start) & (df.index < end)]


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
