# 仕様書 05: MT5 アダプタ（データ取得・将来の発注）

## 目的

FX のデータ取得・取引を MetaTrader 5 (MT5) API で行えるようにする。
spec_01 の `oanda_client` と**同一インターフェース**の `mt5_client` を用意し、
リポジトリの `fetcher` を差し替えるだけでデータソースを切り替えられるようにする。

## 重要な制約（プラットフォーム）

- `MetaTrader5` Python パッケージは **Windows 専用**（Linux 向け wheel なし。
  Windows 版 MT5 ターミナルと IPC 通信する）。本開発機は Linux のため**ネイティブ実行不可**。
- 方針（合意済み）: **アダプタのコードのみ今実装**する。
  - Linux では純粋関数（`parse_rates`）と検証ロジックの**単体テストのみ**実施。
  - 実 IPC（`fetch_rates` / 発注）の疎通は **Windows もしくは Wine ブリッジ + 口座**で後日検証。
- インポートは遅延 + ガード。`MetaTrader5` 不在時は明示的な `RuntimeError` を出す
  （oanda_client が API キー未設定で出すのと同じ思想）。

## スコープ

| 含む | 含まない |
|---|---|
| MT5 ローソク取得 `fetch_rates`（oanda と同一シグネチャ） | 実 IPC の Linux 実行 |
| `parse_rates`（構造化配列 → OHLCV、純粋関数） | 発注の本実装（I/F のみ後日） |
| 通貨ペア表記の OANDA 形式 ⇄ MT5 シンボル変換 | 約定管理・ポジション管理 |
| 初期化・認証（env: MT5_LOGIN/PASSWORD/SERVER） | — |

## 配置

```
backend/ml/data/mt5_client.py   # oanda_client と対になる
```

リポジトリ側は変更不要:
```python
get_ohlcv(pair, gran, start, end, fetcher=mt5_client.fetch_rates)
```

## インターフェース（oanda_client と一致させる）

```python
def fetch_rates(pair: str, granularity: str, start: datetime, end: datetime) -> pd.DataFrame
def parse_rates(rates) -> pd.DataFrame   # MT5 copy_rates_* の戻り（構造化配列）→ OHLCV
```

- 戻り値の規約は spec_01 と同一: 列 `Open/High/Low/Close/Volume`、index は tz-aware **UTC**。
- Volume は MT5 の `tick_volume` を採用（OANDA の tick volume と整合）。
- granularity は `"M5"/"M15"/"H1"`。内部で `mt5.TIMEFRAME_*` に写像。

## シンボル変換

- 内部表記は OANDA 形式 `USD_JPY`。MT5 シンボルは `USDJPY`（ブローカーにより `.r` 等の接尾辞あり）。
- 既定はアンダースコア除去。ブローカー差は `MT5_SYMBOL_SUFFIX`（env、既定空）で吸収。

## 時刻の扱い（注意）

- MT5 のローソク `time` はサーバー時刻のエポック秒。ブローカーのサーバー TZ は UTC とは限らない。
- `parse_rates` はエポック秒を UTC として解釈する。実運用で TZ ズレが判明したら
  サーバー TZ オフセットを env で補正する（後日 Windows 検証時に確定）。

## 初期化・認証

- env: `MT5_LOGIN`（数値）, `MT5_PASSWORD`, `MT5_SERVER`。
- `fetch_rates` は内部で初期化を保証する（未初期化なら `mt5.initialize(...)`）。
- 認証情報が無い／パッケージ不在なら `RuntimeError`(明示メッセージ)。

## 受け入れ基準（テスト観点・Linux で実施可能な範囲）

- `parse_rates` が構造化配列を OHLCV(UTC index) に正しく変換し、`tick_volume`→`Volume`。
- 空入力で空 OHLCV を返す。
- シンボル変換 `USD_JPY`→`USDJPY`（+接尾辞）の検証。
- `MetaTrader5` 不在環境で `fetch_rates` が明示的 `RuntimeError` を送出。
- repository に `fetcher=mt5_client.parse_rates 経由の擬似 fetcher` を注入して差し替え可能なこと
  （ソース非依存設計の確認）。

## 後日（Windows / 口座あり）で行う検証

- 実 `fetch_rates` のページング・期間境界・サーバー TZ。
- 発注 API（`order_send`）の実装と約定確認。

## 追加依存（Windows 環境でのみ）

```
MetaTrader5   # Windows 専用。requirements には環境マーカー付きで記載
```
