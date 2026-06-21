"""マルチスケール GRU + walk-forward ML 戦略。

ml/ パッケージのパイプラインを BaseStrategy の generate_signals() に橋渡しする。

設計方針:
- 学習・予測はすべて generate_signals() 内で完結（モデル保存不要）。
- walk-forward 分割でシグナルを out-of-sample 生成 → 未来リーク防止。
- H1 DataFrame を H4/D1 にリサンプルしてマルチスケール入力を構成。
- 信頼度閾値を下回る予測は 0(フラット)とし、次の予測まで直前シグナルを保持。
- シミュレーター UI で選択できるよう param_schema に対応したパラメータを公開。
- データ不足や torch/ml パッケージ未インストールの場合は全 0 シグナルを返す。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseStrategy


# H1→H4/D1 リサンプル用集計関数
_AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}

# walk-forward ウィンドウ設定（バックテスト環境では H1 を基準足とする）
_WINDOW = {"H1": 48, "H4": 24, "D1": 20}

# triple-barrier ラベル設定（バリア幅=ATR×1.0、最大保有 12H1 バー）
_LABEL = {"k": 1.0, "H": 12}

# HPO なし時に使う固定パラメータ（シミュレーション速度優先）
_DEFAULT_TRAIN_PARAMS = {
    "hidden_dim":    32,
    "num_layers":    1,
    "dropout":       0.3,
    "lr":            1e-3,
    "weight_decay":  1e-4,
    "epochs":        8,
    "batch_size":    128,
}

# データセット構築に最低限必要なサンプル数
_MIN_SAMPLES = 80


class MLStrategy(BaseStrategy):
    """
    マルチスケール GRU + walk-forward による ML シグナル生成戦略。

    H1 → H4/D1 リサンプルを内部で行い、ml.dataset と ml.model を使って
    walk-forward out-of-sample 予測を生成する。
    シミュレーション初回実行時は学習のため数十秒かかる場合がある。
    """

    def __init__(
        self,
        threshold: float = 0.52,
        n_splits:  int   = 3,
        enriched:  int   = 0,   # 0=False, 1=True (UI が bool 未サポートのため int)
    ):
        self.threshold = threshold
        self.n_splits  = n_splits
        self.enriched  = bool(enriched)

    @property
    def name(self) -> str:
        return "ML (GRU)"

    @property
    def param_schema(self) -> dict:
        return {
            "threshold": {"type": "float", "default": 0.52, "min": 0.40, "max": 0.70,
                          "label": "確信度閾値"},
            "n_splits":  {"type": "int",   "default": 3,    "min": 2,    "max": 5,
                          "label": "walk-forward 分割数"},
            "enriched":  {"type": "int",   "default": 0,    "min": 0,    "max": 1,
                          "label": "拡充特徴量 (0=OFF / 1=ON)"},
        }

    # ------------------------------------------------------------------
    # BaseStrategy interface
    # ------------------------------------------------------------------

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        try:
            return self._generate_impl(df)
        except Exception:
            return pd.Series(0, index=df.index, dtype=int)

    # ------------------------------------------------------------------
    # Internal implementation
    # ------------------------------------------------------------------

    def _build_multiscale(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """H1 DataFrame を UTC に変換し、H4/D1 をリサンプルして返す。"""
        if df.index.tz is None:
            df_utc = df.tz_localize("UTC")
        else:
            df_utc = df.tz_convert("UTC")
        h4 = df_utc.resample("4h").agg(_AGG).dropna()
        d1 = df_utc.resample("1D").agg(_AGG).dropna()
        return {"H1": df_utc, "H4": h4, "D1": d1}

    def _generate_impl(self, df: pd.DataFrame) -> pd.Series:
        from ml.dataset import build_dataset
        from ml.model.torch_model import TorchMultiScaleModel
        from ml.training.walk_forward import walk_forward_splits
        from ml.model_protocol import CLASSES

        # 1. マルチスケール化
        data = self._build_multiscale(df)

        # 2. データセット構築 (triple-barrier ラベリング)
        X, y, meta = build_dataset(
            data, _WINDOW, _LABEL,
            base="H1",
            feature_kwargs={"norm_window": 100, "enriched": self.enriched},
        )
        if len(y) < _MIN_SAMPLES:
            return pd.Series(0, index=df.index, dtype=int)

        # 3. walk-forward 分割（n_splits が多すぎてブロック不足なら n_splits を下げる）
        embargo = _LABEL["H"]
        n_splits = self.n_splits
        while n_splits >= 1:
            try:
                splits = walk_forward_splits(len(y), n_splits, embargo)
                break
            except ValueError:
                n_splits -= 1
        else:
            return pd.Series(0, index=df.index, dtype=int)

        # 4. 各 fold で学習 → 検証データの予測
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

        classes = np.asarray(CLASSES)
        signal_map: dict[pd.Timestamp, int] = {}

        for train_idx, valid_idx in splits:
            if len(train_idx) < 30 or len(valid_idx) == 0:
                continue
            model = TorchMultiScaleModel(device=device, seed=42)
            model.fit({tf: X[tf][train_idx] for tf in X}, y[train_idx], _DEFAULT_TRAIN_PARAMS)
            proba = model.predict_proba({tf: X[tf][valid_idx] for tf in X})

            pred_cls   = classes[proba.argmax(axis=1)]
            confidence = proba.max(axis=1)

            for j, idx in enumerate(valid_idx):
                t   = meta.index[idx]
                sig = int(pred_cls[j]) if float(confidence[j]) >= self.threshold else 0
                signal_map[t] = sig

        if not signal_map:
            return pd.Series(0, index=df.index, dtype=int)

        # 5. df のインデックスに予測を配置（UTC で照合）
        if df.index.tz is None:
            df_utc_idx = df.index.tz_localize("UTC")
        else:
            df_utc_idx = df.index.tz_convert("UTC")

        raw = pd.Series(np.nan, index=df.index, dtype=float)
        for t, s in signal_map.items():
            t_utc = t.tz_convert("UTC") if t.tzinfo else pd.Timestamp(t, tz="UTC")
            loc = df_utc_idx.searchsorted(t_utc)
            if loc < len(df) and df_utc_idx[loc] == t_utc:
                raw.iloc[loc] = float(s)

        # 6. forward-fill: 次の予測まで直前のシグナルを保持（0 予測もそのまま保持）
        return raw.ffill().fillna(0).astype(int)
