"""spec_04 モデル本体の単体/結合テスト。

CPU・小規模で高速に回す（再現性のため device='cpu' を固定）。受け入れ基準:
- predict_proba が (N,3)・確率（>=0, 行和≈1）
- 列順が CLASSES=(-1,0,1)
- TradingModel プロトコル適合
- 同一 seed で再現
- 線形分離可能な人工データを多数派より良く学習
- spec_03 の objective/search に実モデルとして組み込んで動く
"""
import numpy as np
import pandas as pd
import pytest
import optuna

from ml.model_protocol import TradingModel, CLASSES
from ml.model.torch_model import TorchMultiScaleModel
from ml.training.objective import make_objective, PENALTY
from ml.training.search import run_search
from ml.training.spaces import default_param_space

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _separable_dataset(n=300, window=8, n_feat=4, seed=0):
    """M5/H1 の2スケール。ラベルは M5 特徴量平均の符号で決まる（学習可能）。"""
    rng = np.random.default_rng(seed)
    m5 = rng.normal(0, 1, (n, window, n_feat)).astype(np.float32)
    h1 = rng.normal(0, 1, (n, window // 2, n_feat)).astype(np.float32)
    signal = m5[:, :, 0].mean(axis=1) + 0.5 * h1[:, :, 0].mean(axis=1)
    y = np.where(signal > 0.4, 1, np.where(signal < -0.4, -1, 0)).astype(int)
    return {"M5": m5, "H1": h1}, y


SMALL_PARAMS = {"hidden_dim": 16, "num_layers": 1, "dropout": 0.0,
                "lr": 0.01, "epochs": 25, "batch_size": 64}


class TestPredictProbaContract:
    def setup_method(self):
        X, y = _separable_dataset()
        self.X, self.y = X, y
        self.model = TorchMultiScaleModel(device="cpu", seed=1)
        self.model.fit(X, y, SMALL_PARAMS)
        self.proba = self.model.predict_proba(X)

    def test_shape_is_n_by_three(self):
        assert self.proba.shape == (len(self.y), len(CLASSES))

    def test_rows_are_probability_distributions(self):
        assert (self.proba >= 0).all()
        assert np.allclose(self.proba.sum(axis=1), 1.0, atol=1e-5)

    def test_satisfies_trading_model_protocol(self):
        assert isinstance(self.model, TradingModel)


class TestEnsemble:
    def test_ensemble_trains_multiple_nets_and_averages(self):
        X, y = _separable_dataset()
        model = TorchMultiScaleModel(device="cpu", seed=1, n_models=3)
        model.fit(X, y, SMALL_PARAMS)
        assert len(model.nets) == 3
        proba = model.predict_proba(X)
        assert proba.shape == (len(y), len(CLASSES))
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_ensemble_differs_from_single_model(self):
        X, y = _separable_dataset()
        single = TorchMultiScaleModel(device="cpu", seed=1, n_models=1)
        single.fit(X, y, SMALL_PARAMS)
        ens = TorchMultiScaleModel(device="cpu", seed=1, n_models=3)
        ens.fit(X, y, SMALL_PARAMS)
        # 平均化により単一モデルとは異なる予測になる（縮退していない）
        assert not np.allclose(single.predict_proba(X), ens.predict_proba(X))


class TestSaveLoad:
    def test_loaded_model_reproduces_predictions(self, tmp_path):
        X, y = _separable_dataset()
        model = TorchMultiScaleModel(device="cpu", seed=5)
        model.fit(X, y, SMALL_PARAMS)
        before = model.predict_proba(X)

        path = tmp_path / "m.pt"
        model.save(path)
        loaded = TorchMultiScaleModel.load(path, device="cpu")

        assert np.allclose(loaded.predict_proba(X), before)

    def test_ensemble_round_trips(self, tmp_path):
        X, y = _separable_dataset()
        model = TorchMultiScaleModel(device="cpu", seed=5, n_models=3)
        model.fit(X, y, SMALL_PARAMS)
        before = model.predict_proba(X)

        path = tmp_path / "ens.pt"
        model.save(path)
        loaded = TorchMultiScaleModel.load(path, device="cpu")

        assert len(loaded.nets) == 3
        assert np.allclose(loaded.predict_proba(X), before)

    def test_save_before_fit_raises(self, tmp_path):
        model = TorchMultiScaleModel(device="cpu")
        with pytest.raises(RuntimeError):
            model.save(tmp_path / "x.pt")


class TestColumnOrderMatchesClasses:
    def test_dominant_class_maps_to_correct_column(self):
        # 全サンプル同一クラス(+1)なら +1 列(index 2)が最大になるはず
        X, _ = _separable_dataset()
        y = np.ones(len(X["M5"]), dtype=int)  # 全部 +1
        model = TorchMultiScaleModel(device="cpu", seed=2)
        model.fit(X, y, SMALL_PARAMS)
        proba = model.predict_proba(X)
        # CLASSES=(-1,0,1) なので +1 は列 index 2
        assert proba.mean(axis=0).argmax() == 2


class TestReproducibility:
    def test_same_seed_gives_identical_predictions(self):
        X, y = _separable_dataset()
        m1 = TorchMultiScaleModel(device="cpu", seed=7)
        m1.fit(X, y, SMALL_PARAMS)
        m2 = TorchMultiScaleModel(device="cpu", seed=7)
        m2.fit(X, y, SMALL_PARAMS)
        assert np.allclose(m1.predict_proba(X), m2.predict_proba(X))


class TestLearnability:
    def test_beats_majority_baseline_on_separable_data(self):
        X, y = _separable_dataset(n=400, seed=3)
        model = TorchMultiScaleModel(device="cpu", seed=3)
        model.fit(X, y, {**SMALL_PARAMS, "epochs": 40})
        proba = model.predict_proba(X)
        pred_idx = proba.argmax(axis=1)
        pred = np.array(CLASSES)[pred_idx]
        acc = (pred == y).mean()
        majority = np.bincount(y + 1).max() / len(y)
        assert acc > majority  # 多数派より良く学習できている


class TestIntegrationWithHPO:
    def _provider(self):
        X, y = _separable_dataset(n=600, seed=5)
        idx = pd.date_range("2024-01-01", periods=len(y), freq="5min", tz="UTC")
        # 損益評価用 meta（ラベルと整合する単純な実現リターン）
        meta = pd.DataFrame({"ret_long": np.where(y >= 0, 0.01, -0.01)}, index=idx)
        return lambda params: (X, y, meta)

    def _space(self, trial):
        return {
            "hidden_dim": trial.suggest_categorical("hidden_dim", [16, 24]),
            "num_layers": 1,
            "dropout": 0.0,
            "lr": 0.01,
            "epochs": trial.suggest_categorical("epochs", [10, 15]),
            "batch_size": 64,
            "threshold": trial.suggest_float("threshold", 0.4, 0.6),
        }

    def test_torch_model_runs_in_objective(self):
        obj = make_objective(
            self._space, self._provider(),
            lambda p: TorchMultiScaleModel(device="cpu", seed=11),
            n_splits=3, embargo=12, min_trades=0,
        )
        study = optuna.create_study(direction="maximize")
        study.optimize(obj, n_trials=2)
        assert np.isfinite(study.best_value)
        assert study.best_value != PENALTY

    def test_run_search_persists_with_torch_model(self, tmp_path):
        storage = f"sqlite:///{tmp_path / 'm.db'}"
        obj = make_objective(
            self._space, self._provider(),
            lambda p: TorchMultiScaleModel(device="cpu", seed=11),
            n_splits=3, embargo=12, min_trades=0,
        )
        study = run_search(obj, n_trials=2, study_name="model_it",
                           storage=storage, artifacts_dir=tmp_path)
        assert len(study.trials) == 2
        assert (tmp_path / "model_it_best.json").exists()


class TestDefaultParamSpace:
    def test_produces_expected_keys(self):
        study = optuna.create_study()
        params = default_param_space(study.ask())
        for key in ("hidden_dim", "num_layers", "dropout", "lr",
                    "weight_decay", "epochs", "batch_size", "threshold"):
            assert key in params
