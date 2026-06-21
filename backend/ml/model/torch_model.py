"""TradingModel を満たす torch モデルラッパー (spec_04)。

spec_03 の HPO / walk-forward からそのまま使える。内部ラベルは {-1,0,1}→{0,1,2} に
写像して学習し、predict_proba は CLASSES=(-1,0,1) の列順で確率を返す。
"""
import numpy as np

from ml.model_protocol import CLASSES

_N_CLASSES = len(CLASSES)


class TorchMultiScaleModel:
    """マルチスケール GRU モデルの学習・推論ラッパー。

    device: "cpu" / "cuda" / None(auto)。再現性が要るテストは "cpu" を指定する。
    """

    def __init__(self, device: str | None = None, seed: int = 42, n_models: int = 1):
        self._device_arg = device
        self.seed = seed
        self.n_models = n_models  # >1 で異なるシードのアンサンブル（分散低減=過学習対策）
        self.nets: list = []
        self.tf_order: list[str] | None = None
        self.tf_specs: dict[str, tuple[int, int]] | None = None
        self.net_kwargs: dict | None = None
        self._device = None

    def fit(self, X: dict[str, np.ndarray], y: np.ndarray, params: dict) -> None:
        import torch

        base_seed = int(params.get("seed", self.seed))
        self._device = self._resolve_device(torch)
        self.tf_order = sorted(X.keys())
        y_idx = (np.asarray(y) + 1).astype(np.int64)  # -1,0,1 -> 0,1,2
        xt = self._to_tensors(torch, X)
        yt = torch.as_tensor(y_idx, device=self._device)
        weight = self._class_weights(torch, y_idx)

        # 保存/再構築に必要なアーキ設定を記録する
        self.tf_specs = {tf: (xt[tf].shape[1], xt[tf].shape[2]) for tf in self.tf_order}
        self.net_kwargs = {
            "hidden_dim": int(params.get("hidden_dim", 32)),
            "num_layers": int(params.get("num_layers", 1)),
            "dropout": float(params.get("dropout", 0.1)),
            "n_classes": _N_CLASSES,
        }

        self.nets = [
            self._fit_one(torch, xt, yt, weight, params, base_seed + i)
            for i in range(self.n_models)
        ]

    def _fit_one(self, torch, xt, yt, weight, params: dict, seed: int):
        from torch import nn
        from ml.model.multiscale_net import MultiScaleNet

        torch.manual_seed(seed)
        net = MultiScaleNet(self.tf_specs, **self.net_kwargs).to(self._device)

        opt = torch.optim.Adam(
            net.parameters(),
            lr=float(params.get("lr", 1e-3)),
            weight_decay=float(params.get("weight_decay", 1e-5)),
        )
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        batch_size = int(params.get("batch_size", 128))
        epochs = int(params.get("epochs", 10))
        n = len(yt)

        net.train()
        generator = torch.Generator(device=self._device).manual_seed(seed)
        for _ in range(epochs):
            perm = torch.randperm(n, generator=generator, device=self._device)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                xb = {tf: xt[tf][idx] for tf in self.tf_order}
                loss = loss_fn(net(xb), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net

    def predict_proba(self, X: dict[str, np.ndarray]) -> np.ndarray:
        import torch

        if not self.nets:
            raise RuntimeError("fit を呼ぶ前に predict_proba は使えません")
        xt = self._to_tensors(torch, X)
        probas = []
        with torch.no_grad():
            for net in self.nets:
                net.eval()
                probas.append(torch.softmax(net(xt), dim=1).cpu().numpy())
        return np.mean(probas, axis=0)  # アンサンブル平均

    def save(self, path) -> None:
        """学習済み重みとアーキ設定をファイルに保存する（再構築に十分な情報を含む）。"""
        import torch

        if not self.nets:
            raise RuntimeError("fit を呼ぶ前に save は使えません")
        from pathlib import Path

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dicts": [net.state_dict() for net in self.nets],
            "tf_order": self.tf_order,
            "tf_specs": self.tf_specs,
            "net_kwargs": self.net_kwargs,
            "n_models": self.n_models,
            "seed": self.seed,
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path, device: str | None = None) -> "TorchMultiScaleModel":
        """save で保存したモデルを読み込み、推論可能な状態で返す。"""
        import torch
        from ml.model.multiscale_net import MultiScaleNet

        model = cls(device=device, seed=0)
        model._device = model._resolve_device(torch)
        payload = torch.load(path, map_location=model._device, weights_only=False)

        model.tf_order = payload["tf_order"]
        model.tf_specs = payload["tf_specs"]
        model.net_kwargs = payload["net_kwargs"]
        model.n_models = payload["n_models"]
        model.seed = payload.get("seed", 0)

        model.nets = []
        for state in payload["state_dicts"]:
            net = MultiScaleNet(model.tf_specs, **model.net_kwargs).to(model._device)
            net.load_state_dict(state)
            net.eval()
            model.nets.append(net)
        return model

    # --- internals ---------------------------------------------------------

    def _to_tensors(self, torch, X: dict[str, np.ndarray]) -> dict:
        return {
            tf: torch.as_tensor(np.asarray(X[tf], dtype=np.float32), device=self._device)
            for tf in self.tf_order
        }

    def _class_weights(self, torch, y_idx: np.ndarray):
        """逆頻度のクラス重み。不在クラスは 0（spec_02 のラベル不均衡を補正）。"""
        counts = np.bincount(y_idx, minlength=_N_CLASSES).astype(float)
        total = counts.sum()
        weights = np.zeros(_N_CLASSES, dtype=np.float32)
        nonzero = counts > 0
        weights[nonzero] = total / (_N_CLASSES * counts[nonzero])
        return torch.as_tensor(weights, device=self._device)

    def _resolve_device(self, torch) -> str:
        if self._device_arg is not None:
            return self._device_arg
        return "cuda" if torch.cuda.is_available() else "cpu"
