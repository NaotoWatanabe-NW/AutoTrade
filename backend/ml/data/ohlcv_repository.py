"""OHLCV の取得 + Parquet キャッシュ + 整形 (spec_01)。

キャッシュは「取得済み範囲（カバレッジ）」をサイドカー JSON で明示的に記録する。
バーの有無（週末ギャップ等）ではなく *取得済み区間* で不足判定するため、
- 排他的 end とバー開始時刻のズレ（最終バーが end より手前）
- 週末などデータが存在しない区間
のいずれでも再取得が暴発しない。

``fetcher`` を差し替え可能にして、口座なしでもキャッシュ/差分ロジックをテストできる。
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from ml.config import CACHE_DIR, OHLCV_COLUMNS
from ml.data.oanda_client import fetch_candles

Fetcher = Callable[[str, str, datetime, datetime], pd.DataFrame]
Interval = tuple[datetime, datetime]


def get_ohlcv(
    pair: str,
    granularity: str,
    start: datetime,
    end: datetime,
    *,
    refresh: bool = False,
    fetcher: Fetcher = fetch_candles,
    cache_dir: Path = CACHE_DIR,
) -> pd.DataFrame:
    """[start, end) の OHLCV を返す。未取得区間のみ fetcher で取得しキャッシュへマージする。"""
    start = _to_utc(start)
    end = _to_utc(end)

    data_path = _data_path(cache_dir, pair, granularity)
    cov_path = _coverage_path(cache_dir, pair, granularity)

    cached = _read_cache(data_path)
    covered = _read_coverage(cov_path)
    if refresh:
        # 要求区間だけを未取得扱いに戻し、確実に取り直す（区間外のカバレッジは保持）
        covered = _subtract_interval(covered, start, end)

    for gap_start, gap_end in _missing_ranges(covered, start, end):
        fresh = fetcher(pair, granularity, gap_start, gap_end)
        cached = _merge(cached, fresh)
        covered = _add_interval(covered, (gap_start, gap_end))

    if cached is not None and not cached.empty:
        _write_cache(data_path, cached)
    _write_coverage(cov_path, covered)

    if cached is None or cached.empty:
        return _empty_ohlcv()
    mask = (cached.index >= start) & (cached.index < end)
    return cached.loc[mask]


# --- カバレッジ（区間）演算 -------------------------------------------------

def _missing_ranges(covered: list[Interval], start: datetime, end: datetime) -> list[Interval]:
    """[start, end) から取得済み区間を差し引いた未取得区間を返す。"""
    if start >= end:
        return []
    gaps: list[Interval] = [(start, end)]
    for a, b in sorted(covered):
        next_gaps: list[Interval] = []
        for gs, ge in gaps:
            if b <= gs or a >= ge:  # 重なりなし
                next_gaps.append((gs, ge))
                continue
            if gs < a:
                next_gaps.append((gs, a))
            if ge > b:
                next_gaps.append((b, ge))
        gaps = next_gaps
    return gaps


def _add_interval(intervals: list[Interval], new: Interval) -> list[Interval]:
    """区間を追加し、隣接・重複をマージして正規化する。"""
    merged = sorted(intervals + [new])
    out: list[Interval] = []
    for s, e in merged:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _subtract_interval(intervals: list[Interval], s: datetime, e: datetime) -> list[Interval]:
    out: list[Interval] = []
    for a, b in intervals:
        if b <= s or a >= e:  # 重なりなし
            out.append((a, b))
            continue
        if a < s:
            out.append((a, s))
        if b > e:
            out.append((e, b))
    return out


# --- 永続化 ----------------------------------------------------------------

def _merge(base: pd.DataFrame | None, fresh: pd.DataFrame) -> pd.DataFrame:
    if fresh is None or fresh.empty:
        return base if base is not None else _empty_ohlcv()
    if base is None or base.empty:
        combined = fresh
    else:
        combined = pd.concat([base, fresh])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined[OHLCV_COLUMNS]


def _data_path(cache_dir: Path, pair: str, granularity: str) -> Path:
    return cache_dir / pair / f"{granularity}.parquet"


def _coverage_path(cache_dir: Path, pair: str, granularity: str) -> Path:
    return cache_dir / pair / f"{granularity}.coverage.json"


def _read_cache(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.sort_index()


def _write_cache(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def _read_coverage(path: Path) -> list[Interval]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text())
    return [
        (datetime.fromisoformat(s), datetime.fromisoformat(e)) for s, e in raw
    ]


def _write_coverage(path: Path, intervals: list[Interval]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [[s.isoformat(), e.isoformat()] for s, e in intervals]
    path.write_text(json.dumps(payload))


def _empty_ohlcv() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC")
    return pd.DataFrame({c: pd.Series(dtype=float) for c in OHLCV_COLUMNS}, index=idx)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
