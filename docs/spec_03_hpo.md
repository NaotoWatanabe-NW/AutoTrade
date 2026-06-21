# 仕様書 03: ハイパーパラメータ並列探索 + walk-forward 検証

## 目的

spec_02 のデータセットに対し、**walk-forward 検証**を前提とした
**ハイパーパラメータ並列探索（HPO）**の枠組みを作る。
GPU はモデルの複雑化ではなく**多数 trial の並列探索**に使う（設計確定事項 [[project-ml-model-design]]）。

## 重要な前提・制約

- GPU は **RTX 3050 / VRAM 6GB**。これは小さめ。
  - → 1モデルを小さく保つ（パラメータ・バッチサイズに上限）。
  - → GPU 上の**同時 trial 数は 1〜2 が現実的**。「並列」は主に
    「逐次に多数 trial を回す（Optuna study）＋ CPU 側 fold 並列」で実現する。
  - 大量同時 GPU 並列が要るなら、後フェーズでクラウド GPU を検討（本仕様の範囲外）。
- 本仕様は**探索フレームワークのみ**。モデル本体（エンコーダー構造）は別仕様で定義し、
  ここでは「モデルを受け取り学習・評価する」インターフェースに依存する。

## 配置

```
backend/ml/
├── training/
│   ├── __init__.py
│   ├── walk_forward.py   # 時系列分割（expanding / rolling window）
│   ├── objective.py      # Optuna 目的関数（損益ベース評価）
│   ├── search.py         # study 実行・並列制御・結果保存
│   └── evaluate.py       # fold ごとの約定シミュレーション + 指標集計
└── model_protocol.py     # モデルが満たすべき I/F（学習・予測）
```

## walk-forward 分割 (`walk_forward.py`)

- **時系列順**に train / validation を切る。シャッフル禁止。
- 方式: expanding window（学習区間を伸ばしつつ検証窓をスライド）を基本とする。

```
fold1: train[0:T1]            valid[T1:T1+V]
fold2: train[0:T1+V]          valid[T1+V:T1+2V]
fold3: train[0:T1+2V]         valid[T1+2V:T1+3V]
...
```

- train と valid の間に**エンバーゴ（gap）**を設ける（ラベルの未来参照分 H 本を捨てる）。
  → triple-barrier のラベルが学習区間に未来を漏らさないため。

## 目的関数 (`objective.py`)

- **最大化対象は損益指標であって分類精度ではない**（accuracy 55% でもスプレッド負けする）。
- 第一目的: 各 fold の validation **シャープレシオの中央値**（外れ値に頑健）。
- 制約/ペナルティ: 最大ドローダウン・取引回数下限（過少取引や過剰取引を弾く）。
- 評価は `evaluate.py` の約定シミュレーション結果（既存 [metrics.py](../backend/simulator/metrics.py) を流用）。

### 探索対象ハイパーパラメータ（初期案）

| カテゴリ | パラメータ | 範囲（暫定） |
|---|---|---|
| データ | ウィンドウ長 M5/M15/H1 | M5:[24,96], H1:[12,48] |
| ラベル | triple-barrier `k`, `H` | k:[1.0,3.0], H:[12,48] |
| モデル | 隠れ次元・層数・dropout・lr | 6GB に収まる上限を設定 |
| 取引 | エントリー確信度しきい値 | [0.5, 0.8] |
| 学習 | batch_size | [32, 256]（VRAM上限で clamp） |

## 約定シミュレーション評価 (`evaluate.py`)

- モデル予測（3値＋確信度）→ しきい値でエントリー判定 → spec_02 の `meta`
  （エントリー価格・ATR・バリア）で損益を計算。
- **スプレッド・スリッページを必ず計上**（これが無いと過大評価になる）。
- 既存 `calc_metrics` でシャープ・最大DD・勝率・PF・取引数を算出。

## 探索実行 (`search.py`)

- ライブラリ: **Optuna**（`MedianPruner` で見込みの低い trial を早期打ち切り）。
- 並列: `study.optimize(..., n_jobs=N)`。**GPU を使う trial は同時 1〜2**に制限し、
  fold 内の前処理など CPU 部分で並列度を稼ぐ。
- 再現性: seed 固定。study は SQLite ストレージに永続化（`optuna.db`）し中断・再開可能。
- 出力: ベストパラメータ・全 trial の指標を `backend/ml/artifacts/` に保存。

## モデル I/F (`model_protocol.py`)

探索が依存する最小契約。具体モデルは別仕様。

```python
class TradingModel(Protocol):
    def fit(self, X: dict[str, np.ndarray], y: np.ndarray, params: dict) -> None: ...
    def predict_proba(self, X: dict[str, np.ndarray]) -> np.ndarray: ...  # (N, 3)
```

## 本番投入条件（再学習サイクル）

- 新モデルが、**直近 fold の validation 損益指標で現行本番モデルを上回った時のみ**差し替え。
- 再学習頻度: 週次 or 月次（毎日は過学習リスク）。スケジューラは別途。

## 受け入れ基準（テスト観点）

- walk-forward の各 fold で valid が必ず train より**未来**、かつエンバーゴ分の gap がある。
- 目的関数が分類精度ではなく損益指標を返している。
- 約定シミュレーションでスプレッド・スリッページが損益に反映される。
- pruner により明らかに悪い trial が途中終了する。
- study が中断後に再開できる（SQLite 永続化）。

## 追加依存

```
optuna
torch          # CUDA 対応版（RTX 3050 / CUDA 12.x）
```

## 未決定事項（実装前に確認）

- 目的関数の第一指標: シャープ中央値で確定か、期待値・Calmar 等にするか。
- fold 数・各 fold の検証窓長（データ総量が決まってから確定）。
- モデル本体の仕様（別途 spec_04 として起こすか）。
