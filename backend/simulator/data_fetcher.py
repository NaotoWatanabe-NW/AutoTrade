import yfinance as yf
import pandas as pd
from datetime import date, timedelta

PAIR_SYMBOLS = {
    "USD_JPY": "USDJPY=X",
    "EUR_USD": "EURUSD=X",
    "GBP_JPY": "GBPJPY=X",
    "EUR_JPY": "EURJPY=X",
}

# yfinance 1h は直近730日のみ。1d は制限なし。
VALID_INTERVALS = ["1h", "1d"]
MAX_DAYS_1H = 729


def fetch_ohlcv(pair: str, interval: str, start: str, end: str) -> pd.DataFrame:
    symbol = PAIR_SYMBOLS.get(pair)
    if symbol is None:
        raise ValueError(f"Unsupported pair: {pair}. Choose from {list(PAIR_SYMBOLS)}")
    if interval not in VALID_INTERVALS:
        raise ValueError(f"Unsupported interval: {interval}. Choose from {VALID_INTERVALS}")

    # 1h データの日付範囲チェック
    if interval == "1h":
        start_dt = date.fromisoformat(start)
        limit = date.today() - timedelta(days=MAX_DAYS_1H)
        if start_dt < limit:
            raise ValueError(
                f"1h データは直近 {MAX_DAYS_1H} 日以内のみ取得可能です。"
                f"開始日を {limit.isoformat()} 以降に設定してください。"
            )

    ticker = yf.Ticker(symbol)
    # auto_adjust=True だと 1h で Adj Close が返るため False を使う
    df = ticker.history(interval=interval, start=start, end=end)

    if df.empty:
        raise RuntimeError(
            f"{pair} のデータが取得できませんでした。"
            "日付範囲・ネットワーク接続を確認してください。"
        )

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("Asia/Tokyo")
    return df
