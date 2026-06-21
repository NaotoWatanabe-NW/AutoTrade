"""spec_03 HPO + walk-forward の単体/結合テスト。

モデル本体は別仕様のため、フレームワーク検証には実装の軽いモデル（sklearn
ロジスティック回帰）を TradingModel として使う（モックではなく実装）。

受け入れ基準:
- walk-forward: valid が必ず train より未来 + embargo の gap
- 目的関数が損益指標（分類精度ではない）を返す / 過少取引はペナルティ
- 約定シミュレーションでスプレッド・スリッページが損益に反映される
- pruner による早期終了を objective が尊重する
- study が SQLite 永続化で再開できる
"""
import numpy as np
import pandas as pd
import pytest
import optuna

from ml.dataset import build_dataset
from ml.model_protocol import CLASSES
from ml.training.walk_forward import walk_forward_splits
from ml.training.evaluate import simulate_trades, simulate_trades_detailed
from ml.training.objective import make_objective, PENALTY
from ml.training.search import run_search

optuna.logging.set_verbosity(optuna.logging.WARNING)


# --- walk-forward ---------------------------------------------------------

class TestWalkForwardSplits:
    def test_valid_is_always_after_train_with_embargo_gap(self):
        splits = walk_forward_splits(n_samples=1000, n_splits=4, embargo=10)
        for train_idx, valid_idx in splits:
            assert valid_idx.min() >= train_idx.max() + 1 + 10

    def test_train_window_expands_across_folds(self):
        splits = walk_forward_splits(n_samples=1000, n_splits=4, embargo=10)
        train_sizes = [len(tr) for tr, _ in splits]
        assert train_sizes == sorted(train_sizes)
        assert train_sizes[0] < train_sizes[-1]

    def test_raises_when_block_smaller_than_embargo(self):
        with pytest.raises(ValueError):
            walk_forward_splits(n_samples=20, n_splits=4, embargo=10)

    def test_no_index_overlap_between_train_and_valid(self):
        for train_idx, valid_idx in walk_forward_splits(1000, 4, 10):
            assert set(train_idx).isdisjoint(set(valid_idx))


# --- 約定シミュレーション ---------------------------------------------------

def _meta(ret_longs):
    idx = pd.date_range("2024-01-01", periods=len(ret_longs), freq="5min", tz="UTC")
    return pd.DataFrame({"ret_long": ret_longs}, index=idx)


def _proba_for(classes, conf=0.9):
    """各サンプルを指定クラス（-1/0/1）に conf の確信度で寄せた (N,3) を作る。"""
    rows = []
    for c in classes:
        row = np.full(3, (1 - conf) / 2)
        row[c + 1] = conf
        rows.append(row)
    return np.array(rows)


class TestSimulateTrades:
    def test_long_predictions_profit_when_returns_positive(self):
        proba = _proba_for([1, 1])
        meta = _meta([0.02, 0.03])
        res = simulate_trades(proba, meta, threshold=0.5, cost=0.0)
        assert res["n_trades"] == 2
        assert res["total_return_pct"] > 0

    def test_short_predictions_lose_when_price_rose(self):
        # ret_long>0（価格上昇）をショートすれば損失
        proba = _proba_for([-1, -1])
        meta = _meta([0.02, 0.03])
        res = simulate_trades(proba, meta, threshold=0.5, cost=0.0)
        assert res["n_trades"] == 2
        assert res["total_return_pct"] < 0

    def test_cost_reduces_pnl(self):
        proba = _proba_for([1, 1])
        meta = _meta([0.02, 0.03])
        free = simulate_trades(proba, meta, threshold=0.5, cost=0.0)
        costly = simulate_trades(proba, meta, threshold=0.5, cost=0.01)
        assert costly["total_return_pct"] < free["total_return_pct"]

    def test_no_trade_below_threshold(self):
        proba = _proba_for([1, 1], conf=0.55)
        meta = _meta([0.02, 0.03])
        res = simulate_trades(proba, meta, threshold=0.9, cost=0.0)
        assert res["n_trades"] == 0

    def test_class_zero_prediction_is_not_traded(self):
        proba = _proba_for([0, 0])
        meta = _meta([0.02, 0.03])
        res = simulate_trades(proba, meta, threshold=0.4, cost=0.0)
        assert res["n_trades"] == 0


class TestSimulateTradesDetailed:
    def test_metrics_match_plain_simulate_trades(self):
        proba = _proba_for([1, -1, 1])
        meta = _meta([0.02, 0.03, -0.01])
        plain = simulate_trades(proba, meta, threshold=0.5, cost=1e-4)
        detail = simulate_trades_detailed(proba, meta, threshold=0.5, cost=1e-4)
        assert detail["metrics"] == plain

    def test_equity_and_trades_record_each_entry(self):
        proba = _proba_for([1, 0, -1])  # 中央は class0 → 非取引
        meta = _meta([0.02, 0.05, 0.01])
        detail = simulate_trades_detailed(proba, meta, threshold=0.5, cost=0.0)
        trades = detail["trades"]
        assert len(trades) == 2  # class0 はスキップ
        assert list(trades["direction"]) == [1, -1]
        # ロング: +0.02、ショート(価格上昇0.01): -0.01 → 最終エクイティ 1+0.02-0.01
        assert detail["equity"].iloc[-1] == pytest.approx(1.0 + 0.02 - 0.01)

    def test_no_trade_returns_empty_equity(self):
        proba = _proba_for([1, 1], conf=0.55)
        meta = _meta([0.02, 0.03])
        detail = simulate_trades_detailed(proba, meta, threshold=0.9, cost=0.0)
        assert detail["metrics"]["n_trades"] == 0
        assert detail["equity"].empty
        assert detail["trades"].empty


# --- 結合: objective + search ----------------------------------------------

class FlattenLogReg:
    """TradingModel を満たす軽量な実モデル（テスト用・sklearn）。"""

    def __init__(self):
        self.model = None

    def fit(self, X, y, params):
        from sklearn.linear_model import LogisticRegression

        self.model = LogisticRegression(C=params.get("C", 1.0), max_iter=2000)
        self.model.fit(self._flatten(X), y)

    def predict_proba(self, X):
        Xf = self._flatten(X)
        p = self.model.predict_proba(Xf)
        full = np.zeros((len(Xf), len(CLASSES)))
        for j, c in enumerate(self.model.classes_):
            full[:, int(c) + 1] = p[:, j]
        return full

    @staticmethod
    def _flatten(X):
        return np.concatenate(
            [X[tf].reshape(len(X[tf]), -1) for tf in sorted(X)], axis=1
        )


FK = {"norm_window": 10, "atr_period": 5, "rsi_period": 5,
      "ma_fast": 5, "ma_slow": 10, "boll_window": 5}


def _build_fixture_dataset():
    rng = np.random.default_rng(7)
    n = 3000
    close = 100 + np.cumsum(rng.normal(0, 0.05, n))
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    m5 = pd.DataFrame(
        {"Open": close, "High": close + 0.08, "Low": close - 0.08,
         "Close": close, "Volume": 0.0},
        index=idx,
    )
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    data = {"M5": m5, "M15": m5.resample("15min").agg(agg).dropna(),
            "H1": m5.resample("1h").agg(agg).dropna()}
    return build_dataset(
        data, {"M5": 16, "M15": 8, "H1": 4}, {"k": 0.5, "H": 24}, feature_kwargs=FK
    )


@pytest.fixture(scope="module")
def fixture_dataset():
    return _build_fixture_dataset()


class TestObjectiveAndSearch:
    def _provider(self, dataset):
        return lambda params: dataset

    def _space(self, trial):
        return {
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
            "threshold": trial.suggest_float("threshold", 0.4, 0.7),
        }

    def test_dataset_fixture_has_mixed_labels(self, fixture_dataset):
        _, y, _ = fixture_dataset
        assert len(y) > 200
        assert len(set(np.unique(y))) >= 2  # 学習可能な程度のクラス多様性

    def test_objective_returns_finite_pnl_metric(self, fixture_dataset):
        obj = make_objective(
            self._space, self._provider(fixture_dataset),
            lambda p: FlattenLogReg(),
            n_splits=3, embargo=24, min_trades=0,
        )
        study = optuna.create_study(direction="maximize")
        study.optimize(obj, n_trials=2)
        assert np.isfinite(study.best_value)
        assert study.best_value != PENALTY

    def test_objective_penalizes_too_few_trades(self, fixture_dataset):
        obj = make_objective(
            self._space, self._provider(fixture_dataset),
            lambda p: FlattenLogReg(),
            n_splits=3, embargo=24, min_trades=10**9,  # 達成不能
        )
        trial = optuna.create_study(direction="maximize").ask(
            {"C": optuna.distributions.FloatDistribution(0.01, 10.0, log=True),
             "threshold": optuna.distributions.FloatDistribution(0.4, 0.7)}
        )
        assert obj(trial) == PENALTY

    def test_objective_respects_pruner(self, fixture_dataset):
        class AlwaysPrune(optuna.pruners.BasePruner):
            def prune(self, study, trial):
                return True

        obj = make_objective(
            self._space, self._provider(fixture_dataset),
            lambda p: FlattenLogReg(),
            n_splits=3, embargo=24, min_trades=0,
        )
        study = optuna.create_study(direction="maximize", pruner=AlwaysPrune())
        study.optimize(obj, n_trials=1)
        assert study.trials[0].state == optuna.trial.TrialState.PRUNED

    def test_search_persists_and_resumes_via_sqlite(self, fixture_dataset, tmp_path):
        storage = f"sqlite:///{tmp_path / 'optuna.db'}"
        obj = make_objective(
            self._space, self._provider(fixture_dataset),
            lambda p: FlattenLogReg(),
            n_splits=3, embargo=24, min_trades=0,
        )
        run_search(obj, n_trials=2, study_name="resume_test",
                   storage=storage, seed=1, artifacts_dir=tmp_path)
        study2 = run_search(obj, n_trials=2, study_name="resume_test",
                            storage=storage, seed=1, artifacts_dir=tmp_path)

        assert len(study2.trials) == 4  # 再開して試行が累積
        assert (tmp_path / "resume_test_best.json").exists()
        assert (tmp_path / "resume_test_trials.csv").exists()
