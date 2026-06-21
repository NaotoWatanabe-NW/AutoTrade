"""spec_01 データ層の単体テスト。

- parse_candles: OANDA JSON のパースと未確定足の除外
- align_multiscale: マルチスケール整列のリーク防止
- ohlcv_repository: Parquet キャッシュと差分取得（実データ生成 fetcher を使用）
"""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ml.config import GRANULARITY_SECONDS, OHLCV_COLUMNS
from ml.data.oanda_client import parse_candles
from ml.data.alignment import align_multiscale
from ml.data import ohlcv_repository


UTC = timezone.utc


def _candle(time_iso: str, o, h, l, c, volume, complete=True) -> dict:
    return {
        "time": time_iso,
        "volume": volume,
        "complete": complete,
        "mid": {"o": str(o), "h": str(h), "l": str(l), "c": str(c)},
    }


class TestParseCandles:
    def test_parses_mid_ohlcv_with_utc_index(self):
        raw = [_candle("2024-01-01T00:00:00.000000000Z", 1.10, 1.12, 1.09, 1.11, 50)]
        df = parse_candles(raw)

        assert list(df.columns) == OHLCV_COLUMNS
        assert df.index.tz is not None and str(df.index.tz) == "UTC"
        row = df.iloc[0]
        assert (row.Open, row.High, row.Low, row.Close, row.Volume) == (
            1.10, 1.12, 1.09, 1.11, 50.0,
        )

    def test_excludes_incomplete_candles(self):
        raw = [
            _candle("2024-01-01T00:00:00Z", 1, 1, 1, 1, 10, complete=True),
            _candle("2024-01-01T00:05:00Z", 2, 2, 2, 2, 20, complete=False),
        ]
        df = parse_candles(raw)

        assert len(df) == 1
        assert df.iloc[0].Close == 1.0

    def test_returns_empty_frame_when_all_incomplete(self):
        raw = [_candle("2024-01-01T00:00:00Z", 1, 1, 1, 1, 10, complete=False)]
        df = parse_candles(raw)

        assert df.empty
        assert list(df.columns) == OHLCV_COLUMNS


def _ohlcv(times: list[datetime], closes: list[float]) -> pd.DataFrame:
    idx = pd.DatetimeIndex(times)
    p = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame(
        {"Open": p, "High": p, "Low": p, "Close": p, "Volume": 0.0}
    )


class TestAlignMultiscaleLeakPrevention:
    """M5 バー t には close 時刻が t より厳密に前の最新 H1 のみを割り当てる。"""

    def setup_method(self):
        base = datetime(2024, 1, 1, tzinfo=UTC)
        # H1 開始 08:00/09:00/10:00 -> close 09:00/10:00/11:00
        h1_times = [base.replace(hour=h) for h in (8, 9, 10)]
        self.h1 = _ohlcv(h1_times, [100.0, 110.0, 120.0])

        m5_times = [
            base.replace(hour=8, minute=55),
            base.replace(hour=9, minute=0),
            base.replace(hour=9, minute=5),
            base.replace(hour=10, minute=0),
            base.replace(hour=10, minute=5),
        ]
        self.m5 = _ohlcv(m5_times, [1, 2, 3, 4, 5])
        self.aligned = align_multiscale(self.m5, {"H1": self.h1})

    def test_no_higher_bar_before_first_close_is_nan(self):
        # 08:55 と 09:00 は、close<t を満たす H1 が無いので NaN
        assert pd.isna(self.aligned.loc[self.m5.index[0], "Close_H1"])
        assert pd.isna(self.aligned.loc[self.m5.index[1], "Close_H1"])

    def test_assigns_latest_strictly_closed_higher_bar(self):
        # 09:05 -> 08:00 H1 (close 09:00 < 09:05)
        assert self.aligned.loc[self.m5.index[2], "Close_H1"] == 100.0
        # 10:00 -> 08:00 H1 (09:00 H1 は close 10:00 で同時刻のため不採用)
        assert self.aligned.loc[self.m5.index[3], "Close_H1"] == 100.0
        # 10:05 -> 09:00 H1 (close 10:00 < 10:05)
        assert self.aligned.loc[self.m5.index[4], "Close_H1"] == 110.0

    def test_every_assigned_higher_bar_closed_before_base_time(self):
        step = pd.Timedelta(seconds=GRANULARITY_SECONDS["H1"])
        close_to_open = {row.Close: t for t, row in self.h1.iterrows()}
        for t in self.aligned.index:
            val = self.aligned.loc[t, "Close_H1"]
            if pd.isna(val):
                continue
            source_open = close_to_open[val]
            assert source_open + step < t  # リークしていないこと

    def test_base_columns_are_preserved(self):
        for col in OHLCV_COLUMNS:
            assert col in self.aligned.columns
            assert self.aligned[col].equals(self.m5[col])


class RecordingFetcher:
    """要求された範囲を記録し、1本/granularity step の決定的なローソクを生成する実 fetcher。"""

    def __init__(self):
        self.calls: list[tuple[datetime, datetime]] = []

    def __call__(self, pair, granularity, start, end) -> pd.DataFrame:
        self.calls.append((start, end))
        step = timedelta(seconds=GRANULARITY_SECONDS[granularity])
        times, closes = [], []
        t = start
        while t < end:
            times.append(t)
            closes.append(float(int(t.timestamp())))  # 時刻由来の決定的な値
            t += step
        if not times:
            return _ohlcv([], []).astype(float)
        df = _ohlcv(times, closes)
        df.index = pd.DatetimeIndex(times, tz="UTC") if df.index.tz is None else df.index
        return df


class TestRepositoryCaching:
    def setup_method(self):
        self.pair = "USD_JPY"
        self.gran = "M5"
        self.start = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
        self.end = datetime(2024, 1, 1, 1, 0, tzinfo=UTC)  # 12 本の M5

    def test_first_call_fetches_full_range_and_persists_parquet(self, tmp_path):
        fetcher = RecordingFetcher()
        df = ohlcv_repository.get_ohlcv(
            self.pair, self.gran, self.start, self.end,
            fetcher=fetcher, cache_dir=tmp_path,
        )

        assert len(df) == 12
        assert fetcher.calls == [(self.start, self.end)]
        assert (tmp_path / self.pair / f"{self.gran}.parquet").exists()

    def test_second_identical_call_uses_cache_without_fetching(self, tmp_path):
        fetcher = RecordingFetcher()
        ohlcv_repository.get_ohlcv(
            self.pair, self.gran, self.start, self.end,
            fetcher=fetcher, cache_dir=tmp_path,
        )
        ohlcv_repository.get_ohlcv(
            self.pair, self.gran, self.start, self.end,
            fetcher=fetcher, cache_dir=tmp_path,
        )

        assert len(fetcher.calls) == 1  # 2回目はキャッシュで充足

    def test_extending_range_fetches_only_the_tail_gap(self, tmp_path):
        fetcher = RecordingFetcher()
        ohlcv_repository.get_ohlcv(
            self.pair, self.gran, self.start, self.end,
            fetcher=fetcher, cache_dir=tmp_path,
        )
        extended_end = self.end + timedelta(hours=1)
        df = ohlcv_repository.get_ohlcv(
            self.pair, self.gran, self.start, extended_end,
            fetcher=fetcher, cache_dir=tmp_path,
        )

        assert len(fetcher.calls) == 2
        tail_call = fetcher.calls[1]
        # 末尾の不足分のみ（キャッシュ最終足以降）を取りに行く
        assert tail_call[1] == extended_end
        assert tail_call[0] >= self.start + timedelta(minutes=55)
        assert len(df) == 24

    def test_refresh_ignores_cache_and_refetches(self, tmp_path):
        fetcher = RecordingFetcher()
        ohlcv_repository.get_ohlcv(
            self.pair, self.gran, self.start, self.end,
            fetcher=fetcher, cache_dir=tmp_path,
        )
        ohlcv_repository.get_ohlcv(
            self.pair, self.gran, self.start, self.end,
            fetcher=fetcher, cache_dir=tmp_path, refresh=True,
        )

        assert len(fetcher.calls) == 2

    def test_empty_range_is_recorded_as_covered_and_not_refetched(self, tmp_path):
        """データの無い区間（週末ギャップ等）も取得済みとして記録し再取得しない。"""

        def empty_fetcher(pair, granularity, start, end):
            empty_fetcher.calls += 1
            return _ohlcv([], [])

        empty_fetcher.calls = 0
        kwargs = dict(fetcher=empty_fetcher, cache_dir=tmp_path)
        df1 = ohlcv_repository.get_ohlcv(self.pair, self.gran, self.start, self.end, **kwargs)
        df2 = ohlcv_repository.get_ohlcv(self.pair, self.gran, self.start, self.end, **kwargs)

        assert df1.empty and df2.empty
        assert empty_fetcher.calls == 1  # 2回目はカバレッジで充足され再取得しない
