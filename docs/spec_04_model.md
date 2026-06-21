# 仕様書 04: モデル本体（マルチスケール方向予測）

## 目的

spec_02 の時間足別テンソル dict を入力に、3値（上/下/様子見）の確率を返すモデルを
実装する。spec_03 の `TradingModel` プロトコルを満たし、HPO・walk-forward から
そのまま使える。

## 制約

- GPU: RTX 3050 / VRAM **6GB**。モデルは小さく保つ。
  - GRU hidden は数十オーダー、層数 1〜2、batch は VRAM に収まる範囲。
  - 「複雑化」より HPO（spec_03）での探索にリソースを使う方針（[[project-ml-model-design]]）。
- PyTorch（CUDA 同梱 wheel）。`device` は既定 auto（cuda 利用可能なら cuda、無ければ cpu）。

## 配置

```
backend/ml/model/
├── __init__.py
├── multiscale_net.py   # nn.Module（時間足別エンコーダー + 融合 + 3値ヘッド）
└── torch_model.py      # TradingModel 実装（fit / predict_proba ラッパー）
```

## アーキテクチャ

```
入力 X = {"M5": (B,48,F), "M15": (B,48,F), "H1": (B,24,F)}
   │  時間足ごとに独立エンコーダー（GRU）
   ├─ EncoderM5 :  GRU(F→H) → 最終隠れ状態 (B,H)
   ├─ EncoderM15:  GRU(F→H) → (B,H)
   └─ EncoderH1 :  GRU(F→H) → (B,H)
   │
   concat → (B, H*ntf) → Dropout → Linear(→ hidden) → ReLU → Linear(→3)
   │
   logits (B,3)  → softmax で確率
```

- 時間足ごとに別エンコーダーにする理由: 各足の時間解像度・パターンを独立に学習し、
  融合層で統合するため（単一系列に潰さない）。
- エンコーダーは GRU を既定とする（LSTM より軽量、TCN は将来の選択肢）。
- 入力テンソルの時間足構成・F（特徴量数）・window は `fit` 時に X の shape から動的に決定。

## 出力とクラス対応

- 出力は logits (B,3)。`predict_proba` は softmax 後の確率 (N,3)。
- 列順は `model_protocol.CLASSES = (-1, 0, 1)`。内部ラベルは {-1,0,1}→{0,1,2} に写像して学習。

## 学習 (`fit`)

- 損失: CrossEntropyLoss。**クラス重み**で不均衡（0 が過多になりがち）を補正
  （spec_02 はラベル分布を出すのみ。重み付けはここで行う）。
- 最適化: Adam（lr, weight_decay は params）。
- 再現性: `torch.manual_seed` を固定。
- ミニバッチ学習。`batch_size` は VRAM 上限で clamp。
- 早期終了等は当面なし（HPO 側の epochs 探索で代替）。

## ハイパーパラメータ（params 経由・spec_03 が探索）

| パラメータ | 既定 | 範囲（spec_03 探索時の目安） |
|---|---|---|
| hidden_dim | 32 | [16, 128]（VRAM で clamp） |
| num_layers | 1 | [1, 2] |
| dropout | 0.1 | [0.0, 0.5] |
| lr | 1e-3 | [1e-4, 1e-2] log |
| weight_decay | 1e-5 | [0, 1e-3] |
| epochs | 10 | [5, 30] |
| batch_size | 128 | [32, 256] |

## TradingModel 適合

```python
class TorchMultiScaleModel:  # model_protocol.TradingModel を満たす
    def fit(self, X: dict[str,np.ndarray], y: np.ndarray, params: dict) -> None: ...
    def predict_proba(self, X: dict[str,np.ndarray]) -> np.ndarray: ...  # (N,3)
```

## 受け入れ基準（テスト観点）

- `predict_proba` が (N,3) を返し、各行が確率（>=0、行和≈1）。
- 列順が CLASSES=(-1,0,1) に一致（{-1,0,1}→{0,1,2} 写像が正しい）。
- `isinstance(model, TradingModel)`（runtime_checkable）で適合。
- 学習がシードで再現する（同一データ・同一seedで同一予測）。
- spec_03 の `make_objective` / `run_search` に実モデルとして組み込んで動く（CPUで小規模）。
- 学習可能性: 線形分離可能な人工データで損失が下がり多数派より良い予測になる。

## 追加依存

```
torch   # CUDA 同梱 wheel（RTX 3050 / CUDA 12.x）
```

## 未決定事項（将来）

- エンコーダーを TCN/Transformer に切替可能にするか（現状 GRU 固定）。
- 確信度しきい値の出力較正（温度スケーリング等）。
