"""Binance ローダーの単体テスト（純粋パース部のみ、ネットワーク非依存）。"""
import pandas as pd
import pytest

from ml.config import OHLCV_COLUMNS
from ml.data.binance_client import fetch_klines, parse_klines


def _kline(open_ms, o, h, l, c, vol, qv=0.0, trades=0, taker=0.0):
    # Binance 12要素形式
    return [open_ms, str(o), str(h), str(l), str(c), str(vol),
            open_ms + 3_599_999, str(qv), trades, str(taker), "0", "0"]


class TestParseKlines:
    def test_parses_ohlcv_with_utc_index(self):
        raw = [_kline(1_700_000_000_000, 100, 110, 95, 105, 12.5)]
        df = parse_klines(raw)
        assert OHLCV_COLUMNS == list(df.columns[:5])
        assert str(df.index.tz) == "UTC"
        row = df.iloc[0]
        assert (row.Open, row.High, row.Low, row.Close, row.Volume) == (100, 110, 95, 105, 12.5)

    def test_index_is_open_time(self):
        raw = [_kline(1_700_000_000_000, 1, 1, 1, 1, 1)]
        df = parse_klines(raw)
        assert df.index[0] == pd.Timestamp("2023-11-14 22:13:20", tz="UTC")

    def test_keeps_crypto_native_columns(self):
        raw = [_kline(1_700_000_000_000, 1, 1, 1, 1, 2, qv=5.0, trades=42, taker=1.2)]
        df = parse_klines(raw)
        assert df.iloc[0]["QuoteVolume"] == 5.0
        assert df.iloc[0]["Trades"] == 42
        assert df.iloc[0]["TakerBuyBase"] == 1.2

    def test_sorts_and_dedups_keeping_last(self):
        raw = [
            _kline(1_700_003_600_000, 2, 2, 2, 2, 1),
            _kline(1_700_000_000_000, 1, 1, 1, 1, 1),
            _kline(1_700_003_600_000, 9, 9, 9, 9, 1),  # 重複 openTime → 後者採用
        ]
        df = parse_klines(raw)
        assert len(df) == 2
        assert df.index.is_monotonic_increasing
        assert df.iloc[-1]["Close"] == 9.0

    def test_empty_returns_empty_ohlcv(self):
        df = parse_klines([])
        assert df.empty
        assert OHLCV_COLUMNS == list(df.columns[:5])


class TestFetchKlinesGuards:
    def test_unsupported_granularity_raises(self):
        from datetime import datetime, timezone
        with pytest.raises(ValueError):
            fetch_klines("BTCUSDT", "M7", datetime(2024, 1, 1, tzinfo=timezone.utc),
                         datetime(2024, 1, 2, tzinfo=timezone.utc))
