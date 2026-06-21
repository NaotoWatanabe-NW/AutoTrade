# 仕様書 01: データ層 (M5 マルチスケール取得)

## 目的

ML予測モデルの学習・推論に必要な、**M5 を基準としたマルチスケール OHLCV データ**を
OANDA から取得・整形・キャッシュする層を整備する。

## 背景と制約

- 既存 [data_fetcher.py](../backend/simulator/data_fetcher.py) は **yfinance** ベースで
  `1h` / `1d` のみ対応。分足（M5）は yfinance では直近約60日しか取れず、学習用途に不足。
- → **M5 データソースは OANDA に切り替える**（CLAUDE.md の Phase 2 デモ口座を利用）。
- 既存の yfinance バックテスター（`/api/backtest`）はそのまま残す。本データ層は ML 用に新規追加。
- GPU は RTX 3050 / VRAM **6GB**。データ層自体には影響しないが、後段でバッチ前提となる
  ため、メモリに乗る単位（パーティション）で返せる設計にする。

## スコープ

| 含む | 含まない |
|---|---|
| OANDA からの M5/M15/H1 ローソク取得 | モデル・特徴量計算（spec_02） |
| 取得データのローカルキャッシュ（Parquet） | リアルタイムストリーミング（後フェーズ） |
| 時間足のアラインメント（M5 基準に上位足を結合可能な形へ） | 注文・約定（trader 層） |
| 欠損・週末ギャップの扱い | — |

## 配置

```
backend/ml/
├── __init__.py
├── data/
│   ├── __init__.py
│   ├── oanda_client.py      # OANDA v20 ラッパー（candles 取得のみ）
│   ├── ohlcv_repository.py  # 取得 + Parquet キャッシュ + 整形
│   └── alignment.py         # M5 基準のマルチスケール整列
└── config.py                # 通貨ペア・時間足・パス等の定数
```

## データ規約（既存に合わせる）

- 列: `Open, High, Low, Close, Volume`（既存 data_fetcher と同一）
- index: tz-aware `DatetimeIndex`、内部は **UTC** で保持し、表示時のみ `Asia/Tokyo`
  （注意: 既存は Asia/Tokyo で保持。ML側は DST やアラインメントの安全性のため **UTC基準**に統一する）
- 通貨ペア表記: `USD_JPY` 形式（OANDA 準拠、既存と同一）

## OANDA クライアント (`oanda_client.py`)

- ライブラリ: `oandapyV20`
- 認証: 環境変数 `OANDA_API_KEY`, `OANDA_ACCOUNT_ID`, `OANDA_ENVIRONMENT`（CLAUDE.md 既定）
- 提供関数:

```python
def fetch_candles(
    pair: str,            # "USD_JPY"
    granularity: str,     # "M5" | "M15" | "H1"
    start: datetime,      # UTC aware
    end: datetime,        # UTC aware
) -> pd.DataFrame:
    """OANDA から OHLCV を取得して返す。"""
```

- OANDA の `count` 上限（1リクエスト 5000 本）を超える範囲は**内部でページング**して連結。
- 価格は `mid`（bid/ask 中値）を使用。`complete=False` の未確定足は**除外**（データリーク防止）。
- Volume は OANDA の `volume`（ティック数）をそのまま採用。

## リポジトリ (`ohlcv_repository.py`)

- キャッシュ形式: **Parquet**（`backend/ml/data/cache/{pair}/{granularity}.parquet`）
- 取得フロー:
  1. キャッシュを読む → 要求範囲の不足分のみ OANDA から取得 → マージして保存
  2. 完全な未確定足は保存しない（最後の足が `complete=True` のもののみ確定保存）
- 提供関数:

```python
def get_ohlcv(pair, granularity, start, end, *, refresh=False) -> pd.DataFrame
```

## アラインメント (`alignment.py`)

マルチスケール入力（spec_02 が消費）のための整列規則。

- 基準は **M5**。各 M5 バー時刻 `t` に対し、その時点で**確定済み**の M15/H1 を割り当てる。
- ルール: バー `t` には、`t` までに **close 済み**の上位足のみを使う
  （例: 09:05 の M5 には、09:00 に確定した H1 ではなく 08:00 確定の H1 を割り当てる）。
  → **未来情報の混入（リーク）を構造的に防ぐ**のが本モジュールの最重要責務。
- 提供関数:

```python
def align_multiscale(
    base_m5: pd.DataFrame,
    higher: dict[str, pd.DataFrame],   # {"M15": df, "H1": df}
) -> pd.DataFrame:
    """M5 index に上位足カラムを suffix 付き（_M15, _H1）で結合。前方埋めは確定足のみ。"""
```

## 欠損・ギャップの扱い

- FX は週末クローズ。**週末ギャップは欠損として埋めない**（連続営業時間のみ連結）。
- 平日内の単発欠損（流動性低下）は前方埋め（ffill）ではなく**当該バーをドロップ**し、
  spec_02 側で「連続性フラグ」を持てるよう、ドロップ箇所が分かる形で返す。

## 受け入れ基準（テスト観点）

- `fetch_candles` が 5000 本超の範囲でページングし、重複・抜けなく連結できる。
- 未確定足が結果に含まれない。
- `align_multiscale` の任意の行で、上位足カラムの参照時刻が必ず基準時刻**以前**である
  （リークがないことをアサート）。
- キャッシュ再取得時、OANDA 呼び出しが不足分のみに限定される。

## 追加依存

```
oandapyV20
pyarrow        # Parquet
```

## 未決定事項（実装前に確認）

- 学習に使う通貨ペアの初期対象（USD_JPY 単独で始めるか、複数同時か）。
- 取得対象期間の長さ（例: 直近2年分の M5）。OANDA デモのレート制限とディスク容量に影響。
