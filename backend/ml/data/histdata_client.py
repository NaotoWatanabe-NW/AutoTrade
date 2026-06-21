"""HistData.com の無料 M1 ヒストリカル CSV を読み込むローダー (口座不要)。

OANDA 口座が無くても本番ターゲット M5 を検証できるよう、HistData の
"Generic ASCII" M1 ファイルを取り込み、M5/M15/H1 へリサンプルする。

設計方針 (oanda_client と対称):
- 純粋関数 ``parse_histdata_csv`` (文字列→OHLCV) と、ファイル I/O を行う
  ``load_histdata_m1`` を分離する。パースはファイル無しでテスト可能。
- 出力は既存データ層と同一契約: 列 = OHLCV_COLUMNS, index = UTC aware,
  ソート済み・重複なし。

HistData ASCII M1 フォーマット (セミコロン区切り・ヘッダ無し):
    YYYYMMDD HHMMSS;Open;High;Low;Close;Volume
- Volume は常に 0 (HistData は FX に出来高を提供しない)。本パイプラインは
  出来高を特徴量に使わないため問題ない。
- タイムゾーンは **EST 固定 (UTC-5, DST なし)**。HistData の仕様であり、
  年初の最初のバー (日曜 17:00 = NY 市場オープン) と整合する。UTC へ変換して返す。
"""
from datetime import timedelta, timezone
from io import StringIO
from pathlib import Path

import pandas as pd

from ml.config import GRANULARITY_SECONDS, OHLCV_COLUMNS

# HistData ASCII の固定タイムゾーン (UTC-5, 夏時間なし)
_HISTDATA_TZ = timezone(timedelta(hours=-5))

# プロジェクトルート直下の data/ を既定の置き場所にする
DATA_DIR = Path(__file__).resolve().parents[3] / "data"

# OANDA 表記 (USD_JPY) → HistData ファイル名のシンボル (USDJPY)
_PAIR_SYMBOLS = {
    "USD_JPY": "USDJPY",
    "EUR_USD": "EURUSD",
    "GBP_JPY": "GBPJPY",
    "EUR_JPY": "EURJPY",
}

# M1 から組み立て可能なリサンプル先 (pandas offset alias)
_RESAMPLE_FREQ = {
    "M5": "5min",
    "M15": "15min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1D",
}

_RESAMPLE_AGG = {
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Volume": "sum",
}


def parse_histdata_csv(text: str) -> pd.DataFrame:
    """HistData ASCII M1 のテキストを OHLCV DataFrame (UTC index) に変換する純粋関数。

    空文字列なら空の OHLCV を返す。EST→UTC 変換・ソート・重複除去を行う。
    """
    return _read_frame(StringIO(text))


def load_histdata_m1(
    pair: str = "USD_JPY",
    data_dir: Path | str = DATA_DIR,
    *,
    days: int | None = None,
) -> pd.DataFrame:
    """data_dir 内の ``DAT_ASCII_<SYM>_M1_*.csv`` を全て読み込み連結した M1 を返す。

    年次ファイルと月次ファイルが混在していても重複は keep="last" で解決する。
    days を与えると最終バーから遡って直近 days 日分だけに絞る (HPO を軽くするため)。
    """
    symbol = _PAIR_SYMBOLS.get(pair)
    if symbol is None:
        raise ValueError(f"Unsupported pair: {pair}. Choose from {list(_PAIR_SYMBOLS)}")

    data_dir = Path(data_dir)
    files = sorted(data_dir.glob(f"DAT_ASCII_{symbol}_M1_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"{data_dir} に DAT_ASCII_{symbol}_M1_*.csv が見つかりません。"
            "HistData の Generic ASCII M1 CSV を配置してください。"
        )

    frames = [_read_frame(f) for f in files]
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return _restrict_days(df, days)


def resample_ohlcv(m1: pd.DataFrame, granularity: str) -> pd.DataFrame:
    """M1 OHLCV を上位足へリサンプルする。バー時刻 = バー開始時刻 (左ラベル左閉)。

    空ビン (週末ギャップ等) は dropna で除外する。
    """
    if granularity not in _RESAMPLE_FREQ:
        raise ValueError(
            f"Unsupported granularity: {granularity}. Choose from {list(_RESAMPLE_FREQ)}"
        )
    out = m1.resample(_RESAMPLE_FREQ[granularity], label="left", closed="left").agg(
        _RESAMPLE_AGG
    )
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def load_histdata_multiscale(
    pair: str = "USD_JPY",
    granularities: tuple[str, ...] = ("M5", "M15", "H1"),
    *,
    data_dir: Path | str = DATA_DIR,
    days: int | None = None,
) -> dict[str, pd.DataFrame]:
    """HistData M1 を読み込み、指定時間足の dict {gran: OHLCV} を返す。

    M5 がネイティブ M1 由来になるため、OANDA 本番ターゲットと同じ周波数で
    マルチスケール検証ができる (run_comparison_histdata から利用)。
    """
    m1 = load_histdata_m1(pair, data_dir, days=days)
    return {g: resample_ohlcv(m1, g) for g in granularities}


# --- internals -------------------------------------------------------------


def _read_frame(filepath_or_buffer) -> pd.DataFrame:
    """ファイルパス/バッファから ASCII M1 を読み、UTC index の OHLCV を返す。"""
    df = pd.read_csv(
        filepath_or_buffer,
        sep=";",
        header=None,
        names=["dt", "Open", "High", "Low", "Close", "Volume"],
        dtype={
            "Open": float, "High": float, "Low": float,
            "Close": float, "Volume": float,
        },
    )
    if df.empty:
        return _empty_ohlcv()

    naive = pd.to_datetime(df["dt"], format="%Y%m%d %H%M%S")
    idx = naive.dt.tz_localize(_HISTDATA_TZ).dt.tz_convert("UTC")
    df = df.drop(columns="dt")
    df.index = pd.DatetimeIndex(idx)
    df.index.name = None
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[OHLCV_COLUMNS]


def _restrict_days(df: pd.DataFrame, days: int | None) -> pd.DataFrame:
    if days is None or df.empty:
        return df
    cutoff = df.index.max() - pd.Timedelta(days=days)
    return df[df.index >= cutoff]


def _empty_ohlcv() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC")
    return pd.DataFrame({c: pd.Series(dtype=float) for c in OHLCV_COLUMNS}, index=idx)
