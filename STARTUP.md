# 起動手順

## バックエンド（FastAPI）

```bash
cd /home/naoto/PythonProject/AutoTrade/backend
/home/naoto/PythonProject/.venv/bin/uvicorn app:app --reload --port 8000
```

- Swagger UI: http://localhost:8000/docs
- ヘルスチェック: http://localhost:8000/health

## フロントエンド（Next.js）

```bash
source ~/.nvm/nvm.sh && nvm use 24
cd /home/naoto/PythonProject/AutoTrade/frontend
npm run dev
```

- アクセス: http://localhost:3000

## 同時起動

ターミナルを2つ開き、バックエンド → フロントエンドの順に起動する。
