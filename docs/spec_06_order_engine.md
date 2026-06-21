# 仕様書 06: 発注エンジン（成行 + OCO + 時間決済）

## 目的

モデルのシグナルを実際の発注に変換する `trader/` を実装する。triple-barrier 戦略に
対応した **成行エントリー + ブローカー側 OCO ブラケット(SL/TP) + 時間決済** を行い、
**リスク定率(2%ルール)** でポジションサイズを自動計算する。

## 注文モデル（合意済み）

- **エントリー = 成行(Market)**: シグナルはバー確定時に出るため即時建玉。バックテスト
  (triple-barrier) との整合を保つ。
- **決済 = OCO ブラケット**: SL=逆指値(±k·ATR)、TP=指値(±k·ATR)。一方約定で他方取消。
  **ブローカー側に置く**ことで、エンジン停止・接続断でも損切りが効く（安全性）。
- **時間バリア(H本)**: 注文種別では表現できないため、エンジンが H 本経過で成行クローズ。
- **サイズ = リスク定率**: `units = 残高 × リスク率 ÷ SL距離(=k·ATR)`。

## プラットフォーム前提

- Linux ではライブ接続不可（MT5=Windows専用、OANDA=口座未開設）。
- **ブローカー抽象 + ペーパーブローカー（実装）**でエンジンを構築・テストする。
  実ブローカー（OANDA/MT5）アダプタは同一 `Broker` IF で後日差し込む。

## 配置

```
backend/risk/
└── position_sizing.py     # 2%ルールのロット計算
backend/trader/
├── broker.py              # Broker Protocol + dataclasses(Side/Position/ClosedTrade) + enums
├── paper_broker.py        # シミュレーションブローカー（OCO評価・約定・残高）
└── engine.py              # TradingEngine（成行+OCO発注、時間決済、サイズ算出）
```

## ドメインモデル

- `Side`: LONG(+1) / SHORT(-1)。`sign` で符号を取得。
- `Position`: id, pair, side, units, entry_price, sl, tp, open_time。
- `ClosedTrade`: position_id, pair, side, units, entry_price, exit_price, open/close_time, pnl, reason。
- `ExitReason`: SL / TP / TIME。

## Broker インターフェース（ブローカー非依存）

```python
class Broker(Protocol):
    def get_balance(self) -> float: ...
    def open_bracket(self, pair, side, units, entry_price, sl_price, tp_price, open_time) -> Position: ...
    def close_position(self, position_id, price, time, reason) -> ClosedTrade: ...
    def list_open_positions(self, pair=None) -> list[Position]: ...
    def on_bar(self, pair, bar) -> list[ClosedTrade]: ...  # バーへ前進し SL/TP 約定を反映
```

- 実ブローカーでは SL/TP はサーバー側 OCO が執行するため `on_bar` はフィルのポーリングに相当。
- ペーパーブローカーは `on_bar` でバー高安に対しブラケット到達を判定する。

## ブラケット到達判定（ペーパー）

- LONG: `low <= sl` で SL、`high >= tp` で TP。SHORT は上下反転。
- **同一バーで SL/TP 両到達は SL を優先**（保守的。triple-barrier の「両到達=不利側」と整合）。
- 約定価格はバリア価格（ギャップ・スリッページは spread で近似計上）。

## エンジンの1バー処理 `process_bar(pair, bar, signal, atr)`

1. `broker.on_bar` でブラケット約定を反映（クローズ収集）。
2. バー番号を進め、保有 H 本以上のポジションを成行クローズ（ExitReason.TIME）。
3. `signal` が LONG/SHORT かつ（既定では）当該ペアに建玉が無ければ:
   - entry = bar.close、SL/TP = entry ∓/± mult·ATR、
   - `units = calc_position_units(balance, risk_pct, entry, sl)`、
   - `broker.open_bracket(...)` で成行+ブラケット発注。
- エントリーバー自身では時間決済・ブラケット判定は行わない（建玉は処理末尾で作成）。

## リスク定率サイジング（2%ルール）

```
risk_amount = balance × risk_pct
sl_distance = |entry - sl|              # = mult·ATR
units       = risk_amount / (sl_distance × quote_to_account)
```

- `quote_to_account`: クォート通貨→口座通貨の換算係数（既定 1.0、口座通貨=クォートを仮定）。
- `risk_pct` 既定 0.02。SL距離 0 や残高 0 は 0 ロット。

## 受け入れ基準（テスト観点）

- サイジング: 残高×リスク率÷SL距離が一致。SL距離0/残高0で0ロット。不正 risk_pct で例外。
- ペーパーブローカー: LONG/SHORT の SL/TP 約定価格と PnL が手計算と一致。OCO（一方のみ約定）。
  同一バー両到達は SL 優先。spread が PnL を減らす。残高が約定で更新。
- エンジン: 成行+ブラケットを発注。H 本経過で TIME 決済。1ペア1建玉制御。
  シグナルからの SL/TP・ロット数が設定通り。フルライフサイクル（建玉→TP/SL/TIME→残高反映）。

## 後日（口座あり）で行うこと

- OANDA/MT5 の Broker アダプタ実装（成行+OCO の実発注、`order_send`/`stopLossOnFill` 等）。
- 約定の遅延・スリッページ・部分約定・スワップ。マーケットセッション制御。通知連携。
