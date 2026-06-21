"""ML データ層・学習層の共通定数と環境設定。

spec_01〜03 が参照する。価格データは UTC 基準で保持し、表示時のみ JST へ変換する
（既存 simulator は Asia/Tokyo 保持だが、ML 側は DST とアラインメントの安全性のため UTC に統一）。
"""
import os
from pathlib import Path

# .env があれば読み込む（python-dotenv 未導入でも動くよう try でガード）
try:
    from dotenv import load_dotenv

    _PROJECT_ROOT = Path(__file__).resolve().parents[2]  # AutoTrade/
    load_dotenv(_PROJECT_ROOT / ".env")
except ImportError:
    pass

ML_DIR = Path(__file__).resolve().parent
CACHE_DIR = ML_DIR / "data" / "cache"
ARTIFACTS_DIR = ML_DIR / "artifacts"

# 既存 simulator と同一の OHLCV 列規約
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# 対象通貨ペア（OANDA 表記）。既存 data_fetcher と同一表記。
PAIRS = ["USD_JPY", "EUR_USD", "GBP_JPY", "EUR_JPY"]

# マルチスケール時間足。M5 を基準に上位足を結合する。
BASE_GRANULARITY = "M5"
GRANULARITIES = ["M5", "M15", "H1"]

# 各時間足の1本あたり秒数（アラインメントのバー終了時刻計算に使う）
# M5/M15/H1 が本番想定。H4/D1 は口座なしで yfinance(H1)から検証する際に使う。
GRANULARITY_SECONDS = {
    "M5": 5 * 60,
    "M15": 15 * 60,
    "H1": 60 * 60,
    "H4": 4 * 60 * 60,
    "D1": 24 * 60 * 60,
}

# マルチスケール入力のデフォルトウィンドウ長（本数）。spec_03 で探索対象になりうる。
DEFAULT_WINDOW = {"M5": 48, "M15": 48, "H1": 24}

# OANDA API 1リクエストの最大ローソク本数
OANDA_MAX_COUNT = 5000

# OANDA 認証（口座開設まで空欄。spec 合意済み）
OANDA_API_KEY = os.getenv("OANDA_API_KEY", "")
OANDA_ACCOUNT_ID = os.getenv("OANDA_ACCOUNT_ID", "")
OANDA_ENVIRONMENT = os.getenv("OANDA_ENVIRONMENT", "practice")

# MT5 認証（spec_05。Windows 環境/口座開設後に設定。Linux ではアダプタ実行不可）
MT5_LOGIN = os.getenv("MT5_LOGIN", "")
MT5_PASSWORD = os.getenv("MT5_PASSWORD", "")
MT5_SERVER = os.getenv("MT5_SERVER", "")
# ブローカー固有のシンボル接尾辞（例: ".r"）。差異吸収用。
MT5_SYMBOL_SUFFIX = os.getenv("MT5_SYMBOL_SUFFIX", "")
