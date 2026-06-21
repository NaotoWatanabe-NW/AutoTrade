"""探索フレームワークが依存するモデルの最小契約 (spec_03)。

モデル本体（時間足別エンコーダー構造）は別仕様で定義する。ここでは HPO が
「モデルを学習し、3値の確率を予測する」ために必要な I/F のみを規定する。
"""
from typing import Protocol, runtime_checkable

import numpy as np

# predict_proba が返す列に対応するクラス順（固定）
CLASSES = (-1, 0, 1)


@runtime_checkable
class TradingModel(Protocol):
    def fit(self, X: dict[str, np.ndarray], y: np.ndarray, params: dict) -> None:
        """時間足別テンソル dict X とラベル y で学習する。"""
        ...

    def predict_proba(self, X: dict[str, np.ndarray]) -> np.ndarray:
        """各サンプルのクラス確率 (N, 3) を CLASSES の順で返す。"""
        ...
