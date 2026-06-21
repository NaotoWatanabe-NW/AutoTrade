"""Binance 公開APIからローソク足を取得する（口座/APIキー不要）。

設計は oanda_client / histdata_client と対称: 純粋関数 parse_klines（テスト可能）と
I/O の fetch_klines を分離。出力は既存データ層と同一契約（OHLCV_COLUMNS, UTC index,
ソート済み・重複なし）＋クリプト固有の列（QuoteVolume/Trades/TakerBuyBase）を付加。
後者は build_features が無視するため build_dataset はそのまま動き、将来の特徴量に使える。

Binance kline は12要素配列: [openTime, O,H,L,C, Volume, closeTime, quoteVol, trades,
takerBuyBase, takerBuyQuote, ignore]。index = openTime（バー開始, UTC）で本系の規約と一致。
"""
import json
import time
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from ml.config import OHLCV_COLUMNS

SPOT_URL = "https://api.binance.com/api/v3/klines"
FUTURES_URL = "https://fapi.binance.com/fapi/v1/klines"
FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"

# 本系の時間足名 → Binance interval / ミリ秒
_INTERVAL = {"M5": "5m", "M15": "15m", "H1": "1h", "H4": "4h", "H8": "8h", "D1": "1d"}
_INTERVAL_MS = {
    "5m": 300_000, "15m": 900_000, "1h": 3_600_000,
    "4h": 14_400_000, "8h": 28_800_000, "1d": 86_400_000,
}
_EXTRA_COLUMNS = ["QuoteVolume", "Trades", "TakerBuyBase"]


def parse_klines(raw: list) -> pd.DataFrame:
    """Binance klines 配列を OHLCV(+クリプト列) DataFrame (UTC index) に変換する純粋関数。"""
    rows = []
    for k in raw:
        rows.append({
            "time": int(k[0]),
            "Open": float(k[1]), "High": float(k[2]), "Low": float(k[3]),
            "Close": float(k[4]), "Volume": float(k[5]),
            "QuoteVolume": float(k[7]), "Trades": int(k[8]),
            "TakerBuyBase": float(k[9]),
        })
    if not rows:
        return _empty()
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.set_index("time").sort_index()
    df.index.name = None
    df = df[~df.index.duplicated(keep="last")]
    return df[OHLCV_COLUMNS + _EXTRA_COLUMNS]


def fetch_klines(
    symbol: str, granularity: str, start: datetime, end: datetime,
    *, base_url: str = SPOT_URL, limit: int = 1000, pause: float = 0.05,
) -> pd.DataFrame:
    """[start, end) のローソクをページングで取得する。start/end は tz-aware。"""
    if granularity not in _INTERVAL:
        raise ValueError(f"Unsupported granularity: {granularity}. {list(_INTERVAL)}")
    interval = _INTERVAL[granularity]
    step = _INTERVAL_MS[interval]
    s_ms = int(_to_utc(start).timestamp() * 1000)
    e_ms = int(_to_utc(end).timestamp() * 1000)

    frames: list[pd.DataFrame] = []
    cursor = s_ms
    while cursor < e_ms:
        url = (f"{base_url}?symbol={symbol}&interval={interval}"
               f"&startTime={cursor}&endTime={e_ms}&limit={limit}")
        raw = _get(url)
        if not raw:
            break
        frames.append(parse_klines(raw))
        nxt = int(raw[-1][0]) + step
        if nxt <= cursor:
            break
        cursor = nxt
        if len(raw) < limit:
            break
        time.sleep(pause)

    if not frames:
        return _empty()
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[(df.index >= _to_utc(start)) & (df.index < _to_utc(end))]


def load_binance_multiscale(
    symbol: str = "BTCUSDT",
    granularities: tuple[str, ...] = ("H1", "H4", "D1"),
    *, days: int = 1460, base_url: str = SPOT_URL,
) -> dict[str, pd.DataFrame]:
    """指定時間足を Binance からネイティブ取得して {gran: OHLCV} を返す。"""
    from datetime import timedelta

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    return {g: fetch_klines(symbol, g, start, end, base_url=base_url) for g in granularities}


def fetch_funding(
    symbol: str, start: datetime, end: datetime,
    *, limit: int = 1000, pause: float = 0.05,
) -> pd.Series:
    """無期限先物のファンディングレート時系列（8h毎, fundingTime index, UTC）を返す。

    ポジショニング偏りの代理。正=ロング過熱(コントラリアン弱気), 負=ショート過熱。
    """
    s_ms = int(_to_utc(start).timestamp() * 1000)
    e_ms = int(_to_utc(end).timestamp() * 1000)
    times: list[int] = []
    rates: list[float] = []
    cursor = s_ms
    while cursor < e_ms:
        url = f"{FUNDING_URL}?symbol={symbol}&startTime={cursor}&endTime={e_ms}&limit={limit}"
        raw = _get(url)
        if not raw:
            break
        for r in raw:
            times.append(int(r["fundingTime"]))
            rates.append(float(r["fundingRate"]))
        nxt = int(raw[-1]["fundingTime"]) + 1
        if nxt <= cursor:
            break
        cursor = nxt
        if len(raw) < limit:
            break
        time.sleep(pause)

    if not times:
        return pd.Series(dtype=float)
    ser = pd.Series(rates, index=pd.to_datetime(times, unit="ms", utc=True))
    return ser[~ser.index.duplicated(keep="last")].sort_index()


# --- internals -------------------------------------------------------------


def _get(url: str) -> list:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _empty() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC")
    cols = OHLCV_COLUMNS + _EXTRA_COLUMNS
    return pd.DataFrame({c: pd.Series(dtype=float) for c in cols}, index=idx)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
