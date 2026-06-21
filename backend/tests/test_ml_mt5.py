"""spec_05 MT5 アダプタの単体テスト（Linux で実施可能な範囲）。

MetaTrader5 は Windows 専用のため、純粋関数 parse_rates / シンボル変換 / 不在時の
明示エラー / リポジトリのソース差し替え可能性を検証する。実 IPC は対象外。
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from ml.config import OHLCV_COLUMNS
from ml.data import mt5_client, ohlcv_repository

UTC = timezone.utc


def _mt5_rates(times_open_close):
    """MT5 copy_rates_* 風の構造化配列を作る。各要素 (epoch, o,h,l,c, tick_vol)。"""
    dtype = [
        ("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
        ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8"),
    ]
    rows = [(t, o, h, l, c, v, 1, 0) for (t, o, h, l, c, v) in times_open_close]
    return np.array(rows, dtype=dtype)


class TestParseRates:
    def test_converts_structured_array_to_ohlcv_utc(self):
        epoch = int(datetime(2024, 1, 1, 0, 0, tzinfo=UTC).timestamp())
        rates = _mt5_rates([(epoch, 1.10, 1.12, 1.09, 1.11, 50)])
        df = mt5_client.parse_rates(rates)

        assert list(df.columns) == OHLCV_COLUMNS
        assert str(df.index.tz) == "UTC"
        row = df.iloc[0]
        assert (row.Open, row.High, row.Low, row.Close, row.Volume) == (1.10, 1.12, 1.09, 1.11, 50.0)

    def test_uses_tick_volume_as_volume(self):
        epoch = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp())
        rates = _mt5_rates([(epoch, 1, 1, 1, 1, 777)])
        df = mt5_client.parse_rates(rates)
        assert df.iloc[0].Volume == 777.0

    def test_empty_input_returns_empty_ohlcv(self):
        df = mt5_client.parse_rates(np.array([], dtype=[("time", "i8")]))
        assert df.empty
        assert list(df.columns) == OHLCV_COLUMNS

    def test_sorts_and_dedups_by_time(self):
        e0 = int(datetime(2024, 1, 1, 0, 0, tzinfo=UTC).timestamp())
        e1 = int(datetime(2024, 1, 1, 0, 5, tzinfo=UTC).timestamp())
        rates = _mt5_rates([(e1, 2, 2, 2, 2, 1), (e0, 1, 1, 1, 1, 1), (e1, 9, 9, 9, 9, 9)])
        df = mt5_client.parse_rates(rates)
        assert list(df.index) == [
            pd.Timestamp(e0, unit="s", tz="UTC"),
            pd.Timestamp(e1, unit="s", tz="UTC"),
        ]
        assert df.iloc[-1].Close == 9.0  # 重複は last


class TestSymbolConversion:
    def test_strips_underscore(self):
        assert mt5_client.to_mt5_symbol("USD_JPY") == "USDJPY"

    def test_appends_suffix_when_configured(self, monkeypatch):
        monkeypatch.setattr(mt5_client, "MT5_SYMBOL_SUFFIX", ".r")
        assert mt5_client.to_mt5_symbol("EUR_USD") == "EURUSD.r"


class TestFetchRatesGuards:
    def test_unsupported_granularity_raises(self):
        with pytest.raises(ValueError):
            mt5_client.fetch_rates(
                "USD_JPY", "M1",
                datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 2, tzinfo=UTC),
            )

    def test_missing_metatrader5_raises_runtime_error(self):
        # Linux では MetaTrader5 が import できないため明示的 RuntimeError
        with pytest.raises(RuntimeError, match="MetaTrader5"):
            mt5_client.fetch_rates(
                "USD_JPY", "M5",
                datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 2, tzinfo=UTC),
            )


class TestSourceSwappable:
    """リポジトリがソース非依存（fetcher 差し替え）で動くことの確認。"""

    def test_repository_works_with_mt5_style_fetcher(self, tmp_path):
        def mt5_style_fetcher(pair, granularity, start, end):
            # parse_rates を通った形（OHLCV/UTC）を返す擬似 MT5 ソース
            step = 300
            epochs = range(int(start.timestamp()), int(end.timestamp()), step)
            rates = _mt5_rates([(e, 1, 1, 1, 1, 1) for e in epochs])
            return mt5_client.parse_rates(rates)

        df = ohlcv_repository.get_ohlcv(
            "USD_JPY", "M5",
            datetime(2024, 1, 1, 0, 0, tzinfo=UTC),
            datetime(2024, 1, 1, 1, 0, tzinfo=UTC),
            fetcher=mt5_style_fetcher, cache_dir=tmp_path,
        )
        assert len(df) == 12
        assert list(df.columns) == OHLCV_COLUMNS
