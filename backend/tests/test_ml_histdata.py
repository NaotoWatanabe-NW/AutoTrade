"""HistData ローカル M1 ローダーの単体テスト。

- parse_histdata_csv: ASCII パース / EST→UTC 変換 / ソート・重複除去
- resample_ohlcv: M1→上位足の集計と空ビン除外
- load_histdata_m1 / load_histdata_multiscale: 複数ファイル連結・days 絞り込み

実ファイル (tmp_path に本物の HistData 形式で書き出す) を使い、モックは使わない。
"""
import pandas as pd
import pytest

from ml.config import OHLCV_COLUMNS
from ml.data.histdata_client import (
    load_histdata_m1,
    load_histdata_multiscale,
    parse_histdata_csv,
    resample_ohlcv,
)


def _line(ymd_hms: str, o, h, l, c, vol=0) -> str:
    return f"{ymd_hms};{o:.6f};{h:.6f};{l:.6f};{c:.6f};{vol}"


class TestParseHistdataCsv:
    def test_parses_semicolon_ascii_into_ohlcv_columns(self):
        text = _line("20240101 120000", 1.10, 1.12, 1.09, 1.11)
        df = parse_histdata_csv(text)

        assert list(df.columns) == OHLCV_COLUMNS
        row = df.iloc[0]
        assert (row.Open, row.High, row.Low, row.Close) == (1.10, 1.12, 1.09, 1.11)

    def test_converts_est_timestamp_to_utc(self):
        # HistData は EST(UTC-5) 固定。12:00 EST は 17:00 UTC になる。
        df = parse_histdata_csv(_line("20240101 120000", 1, 1, 1, 1))

        assert str(df.index.tz) == "UTC"
        assert df.index[0] == pd.Timestamp("2024-01-01 17:00:00", tz="UTC")

    def test_sorts_and_dedups_keeping_last(self):
        text = "\n".join([
            _line("20240101 120100", 2, 2, 2, 2),
            _line("20240101 120000", 1, 1, 1, 1),   # 後から来た早い時刻
            _line("20240101 120100", 9, 9, 9, 9),   # 重複時刻 → 後者を採用
        ])
        df = parse_histdata_csv(text)

        assert list(df.index) == [
            pd.Timestamp("2024-01-01 17:00:00", tz="UTC"),
            pd.Timestamp("2024-01-01 17:01:00", tz="UTC"),
        ]
        assert df.loc[pd.Timestamp("2024-01-01 17:01:00", tz="UTC"), "Close"] == 9.0

    def test_empty_text_returns_empty_ohlcv(self):
        df = parse_histdata_csv("")

        assert df.empty
        assert list(df.columns) == OHLCV_COLUMNS
        assert str(df.index.tz) == "UTC"


class TestResampleOhlcv:
    def _m1(self, n_min: int) -> pd.DataFrame:
        idx = pd.date_range("2024-01-01 17:00", periods=n_min, freq="1min", tz="UTC")
        close = pd.Series(range(1, n_min + 1), index=idx, dtype=float)
        return pd.DataFrame(
            {"Open": close, "High": close + 0.5, "Low": close - 0.5,
             "Close": close, "Volume": 0.0}
        )

    def test_m5_aggregates_ohlc_within_bin(self):
        m5 = resample_ohlcv(self._m1(5), "M5")

        assert len(m5) == 1
        bar = m5.iloc[0]
        assert m5.index[0] == pd.Timestamp("2024-01-01 17:00:00", tz="UTC")  # 左ラベル
        assert bar.Open == 1.0            # first
        assert bar.High == 5.5            # max(close+0.5)
        assert bar.Low == 0.5             # min(close-0.5)
        assert bar.Close == 5.0           # last

    def test_drops_empty_bins_from_gaps(self):
        # 17:00台 5本 + 18:00台 5本、間の 17:05〜17:55 はデータ無し
        a = self._m1(5)
        b = self._m1(5)
        b.index = pd.date_range("2024-01-01 18:00", periods=5, freq="1min", tz="UTC")
        m5 = resample_ohlcv(pd.concat([a, b]), "M5")

        assert len(m5) == 2  # 空ビンは除外され連続2本ではなく実データの2本のみ
        assert list(m5.index) == [
            pd.Timestamp("2024-01-01 17:00:00", tz="UTC"),
            pd.Timestamp("2024-01-01 18:00:00", tz="UTC"),
        ]

    def test_unsupported_granularity_raises(self):
        with pytest.raises(ValueError):
            resample_ohlcv(self._m1(5), "M7")


class TestLoadHistdataFiles:
    def _write(self, data_dir, name, start_day, n_days):
        """USDJPY M1 を 1分刻みで n_days 日ぶん書く（各日 0:00 から 60 本）。"""
        lines = []
        for d in range(n_days):
            day = pd.Timestamp(start_day) + pd.Timedelta(days=d)
            for m in range(60):
                ts = (day + pd.Timedelta(minutes=m)).strftime("%Y%m%d %H%M%S")
                lines.append(_line(ts, 150, 150.1, 149.9, 150.05))
        (data_dir / name).write_text("\n".join(lines))

    def test_concatenates_multiple_files(self, tmp_path):
        self._write(tmp_path, "DAT_ASCII_USDJPY_M1_2024.csv", "2024-01-01", 2)
        self._write(tmp_path, "DAT_ASCII_USDJPY_M1_2025.csv", "2025-01-01", 2)

        df = load_histdata_m1("USD_JPY", tmp_path)

        assert len(df) == 4 * 60  # 2日 + 2日 × 60本
        assert df.index.is_monotonic_increasing
        assert df.index.min().year == 2024 and df.index.max().year == 2025

    def test_days_filter_keeps_only_recent_window(self, tmp_path):
        self._write(tmp_path, "DAT_ASCII_USDJPY_M1_2024.csv", "2024-01-01", 10)

        df = load_histdata_m1("USD_JPY", tmp_path, days=2)

        # 最終バーから遡って 2 日分のみ（最後の約 2 日 = 3 日ぶんの先頭まで）
        assert df.index.max() - df.index.min() <= pd.Timedelta(days=2)
        assert len(df) < 10 * 60

    def test_missing_files_raise_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_histdata_m1("USD_JPY", tmp_path)

    def test_unsupported_pair_raises(self, tmp_path):
        with pytest.raises(ValueError):
            load_histdata_m1("XAU_USD", tmp_path)

    def test_multiscale_returns_requested_granularities_from_m1(self, tmp_path):
        self._write(tmp_path, "DAT_ASCII_USDJPY_M1_2024.csv", "2024-01-01", 1)

        data = load_histdata_multiscale(
            "USD_JPY", ("M5", "M15"), data_dir=tmp_path
        )

        assert set(data) == {"M5", "M15"}
        # 60 分の連続 M1 → M5 は 12 本、M15 は 4 本
        assert len(data["M5"]) == 12
        assert len(data["M15"]) == 4
        for df in data.values():
            assert list(df.columns) == OHLCV_COLUMNS
