# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

全自動FX投資システム。OANDAのリアル口座で自動売買を行い、取引実績の記録・可視化・シミュレーションを提供する。

### 開発フェーズ

1. **Phase 1: シミュレーター** — yfinance / Alpha Vantage のデータで戦略ロジックを開発・バックテスト
2. **Phase 2: デモ口座検証** — OANDAデモ口座（無料）でAPIを使ったペーパートレード
3. **Phase 3: 本番移行** — OANDA本番口座で実運用（Phase 2完了後）

## Architecture

```text
AutoTrade/
├── backend/            # Python FastAPI サーバー
│   ├── trader/         # 自動取引エンジン (常時稼働デーモン)
│   ├── strategy/       # 取引戦略ロジック (各戦略を独立モジュールに)
│   ├── simulator/      # リアルデータを使ったバックテスト・シミュレーター
│   ├── risk/           # リスク管理 (ポジションサイズ計算、損失上限)
│   ├── database/       # SQLite/PostgreSQL モデルと操作
│   ├── notifier/       # 通知 (LINE Notify / Discord Webhook)
│   ├── api/            # FastAPI エンドポイント (フロントエンド向け REST API)
│   └── main.py         # エントリーポイント
└── frontend/           # Next.js ダッシュボード
    ├── app/            # App Router ページ
    ├── components/     # UIコンポーネント
    └── lib/            # APIクライアント、ユーティリティ
```

## Tech Stack

### Backend

- Python 3.12, FastAPI (REST API)
- OANDA v20 REST API (`oandapyV20` ライブラリ)
- SQLite (開発) / PostgreSQL (本番) — SQLAlchemy ORM
- APScheduler または asyncio ループで定期実行

### Frontend

- Next.js (App Router), TypeScript
- Recharts または Plotly.js でチャート表示
- Tailwind CSS

### Shared Virtual Env (parent directory)

- `/home/naoto/PythonProject/.venv` (Python 3.12.3)
- Activate: `source /home/naoto/PythonProject/.venv/bin/activate`
- Dependencies: `/home/naoto/PythonProject/requirements.txt`

## Features

### 自動取引エンジン (`trader/`)

- OANDA APIを使ったリアルタイム注文・決済
- 複数通貨ペア対応
- 戦略ごとに有効/無効を切り替え可能

### 取引戦略 (`strategy/`)

- 各戦略は共通インターフェースを実装する独立モジュール
- 例: 移動平均クロス、RSI逆張り、ブレイクアウト
- バックテストと本番で同じ戦略コードを使い回す

### シミュレーター・バックテスト (`simulator/`)

- 戦略パラメータの最適化
- 収益曲線・ドローダウン・シャープレシオを出力
- **データソース**: yfinance（開発初期）→ OANDAデモ口座API（精度検証）→ OANDA本番（本番移行後）
  - yfinance: `USDJPY=X` 等で日足・時間足を取得（OANDA口座不要）
  - Alpha Vantage: 無料APIキーで分足データを取得可能
  - OANDAデモ口座: 無料・審査不要。本番と同一APIで動作確認できる

### リスク管理 (`risk/`)

- 口座残高に対するポジションサイズ自動計算（例: 2%ルール）
- 1日の最大損失額に達したら自動停止
- ストップロス・テイクプロフィットの自動設定

### 記録・ダッシュボード

- 全約定履歴をDBに保存
- 損益グラフ、勝率、プロフィットファクター、最大ドローダウンを表示
- オープンポジションのリアルタイム表示

### 通知 (`notifier/`)

- 約定・損切り・利確・エラー発生時に LINE Notify または Discord Webhook で通知

### マーケットセッション制御

- 流動性の低い時間帯（週末・祝日・特定セッション外）は自動的に取引停止

## Environment Variables

```env
OANDA_API_KEY=
OANDA_ACCOUNT_ID=
OANDA_ENVIRONMENT=practice  # or live
DATABASE_URL=sqlite:///autotrade.db
LINE_NOTIFY_TOKEN=          # オプション
DISCORD_WEBHOOK_URL=        # オプション
```

## Development Commands

```bash
# Backend — FastAPI 開発サーバー (backend/ ディレクトリで実行)
cd backend
/home/naoto/PythonProject/.venv/bin/uvicorn app:app --reload --port 8000

# Frontend — Node 24 が必要 (nvm use 24)
source ~/.nvm/nvm.sh && nvm use 24
cd frontend
npm run dev   # http://localhost:3000

# API ドキュメント
# http://localhost:8000/docs

# テスト
/home/naoto/PythonProject/.venv/bin/pytest backend/tests/
```

### yfinance 1h データの制限

- 直近 729 日以内の日付のみ取得可能
- 例: 今日が 2026-05-28 なら start は 2024-06-06 以降を指定
- 日足 (1d) は制限なし

## Key Design Decisions

- **戦略の分離**: `strategy/` 内の各クラスは `generate_signal(candles) -> Signal` の共通インターフェースを実装し、バックテストと本番で同一コードを使う
- **常時稼働**: `trader/` はメインループを持ち、`asyncio` または APScheduler で定期的に価格を取得してシグナルを評価する
- **DB スキーマ**: `trades` テーブル（約定履歴）、`signals` テーブル（シグナルログ）、`positions` テーブル（オープンポジション）
- **フロントエンドはAPIのみ依存**: フロントエンドは FastAPI の REST エンドポイントのみを叩く。DBに直接アクセスしない
