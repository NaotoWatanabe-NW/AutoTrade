#!/bin/bash
# AutoTrade シミュレータ起動スクリプト
# バックエンド (FastAPI) とフロントエンド (Next.js) を同時に起動します。
# Ctrl+C で両方を終了します。

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_BIN="$HOME/PythonProject/.venv/bin"
NODE_BIN="$HOME/.nvm/versions/node/v24.14.1/bin"

BACKEND_PORT=8000
FRONTEND_PORT=3000

# ─── カラー定義 ───────────────────────────────────────────────
RESET='\033[0m'
BOLD='\033[1m'
BLUE='\033[0;34m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'

# ─── ユーティリティ ───────────────────────────────────────────
log()     { echo -e "${BOLD}[AutoTrade]${RESET} $*"; }
log_b()   { echo -e "${BLUE}[Backend  ]${RESET} $*"; }
log_f()   { echo -e "${GREEN}[Frontend ]${RESET} $*"; }
log_err() { echo -e "${RED}[ERROR    ]${RESET} $*" >&2; }

port_in_use() {
    ss -tlnp 2>/dev/null | grep -q ":$1 " || \
    lsof -i ":$1" -sTCP:LISTEN -t &>/dev/null
}

# ─── 前提チェック ─────────────────────────────────────────────
if [ ! -f "$VENV_BIN/uvicorn" ]; then
    log_err "uvicorn が見つかりません: $VENV_BIN/uvicorn"
    log_err "cd backend && pip install -r requirements.txt を実行してください。"
    exit 1
fi

if [ ! -f "$NODE_BIN/npm" ]; then
    log_err "npm (Node 24) が見つかりません: $NODE_BIN/npm"
    log_err "nvm install 24 を実行してください。"
    exit 1
fi

if port_in_use "$BACKEND_PORT"; then
    log_err "ポート $BACKEND_PORT は使用中です。既存のバックエンドを終了してから再実行してください。"
    exit 1
fi

if port_in_use "$FRONTEND_PORT"; then
    log_err "ポート $FRONTEND_PORT は使用中です。既存のフロントエンドを終了してから再実行してください。"
    exit 1
fi

# ─── シャットダウンハンドラ ───────────────────────────────────
BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
    echo ""
    log "${YELLOW}シャットダウン中...${RESET}"
    [ -n "$BACKEND_PID"  ] && kill "$BACKEND_PID"  2>/dev/null && log_b  "停止しました (PID: $BACKEND_PID)"
    [ -n "$FRONTEND_PID" ] && kill "$FRONTEND_PID" 2>/dev/null && log_f "停止しました (PID: $FRONTEND_PID)"
    wait "$BACKEND_PID"  2>/dev/null || true
    wait "$FRONTEND_PID" 2>/dev/null || true
    log "終了しました。"
    exit 0
}
trap cleanup INT TERM

# ─── バックエンド起動 ─────────────────────────────────────────
log_b "起動中 → http://localhost:$BACKEND_PORT"
cd "$PROJECT_DIR/backend"
"$VENV_BIN/uvicorn" app:app --reload --port "$BACKEND_PORT" 2>&1 \
    | while IFS= read -r line; do echo -e "${BLUE}[Backend  ]${RESET} $line"; done &
BACKEND_PID=$!

# ─── フロントエンド起動 ───────────────────────────────────────
log_f "起動中 → http://localhost:$FRONTEND_PORT"
cd "$PROJECT_DIR/frontend"
"$NODE_BIN/npm" run dev -- --port "$FRONTEND_PORT" 2>&1 \
    | while IFS= read -r line; do echo -e "${GREEN}[Frontend ]${RESET} $line"; done &
FRONTEND_PID=$!

# ─── 起動完了メッセージ ───────────────────────────────────────
sleep 2
echo ""
echo -e "  ${BOLD}${CYAN}AutoTrade シミュレータが起動しました${RESET}"
echo -e "  ┌───────────────────────────────────────────────────────┐"
echo -e "  │  ダッシュボード  : ${GREEN}http://localhost:$FRONTEND_PORT${RESET}             │"
echo -e "  │  API ドキュメント: ${BLUE}http://localhost:$BACKEND_PORT/docs${RESET}          │"
echo -e "  └───────────────────────────────────────────────────────┘"
echo -e "  ${YELLOW}Ctrl+C で終了${RESET}"
echo ""

wait
