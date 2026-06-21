"""Optuna 目的関数 (spec_03)。

最大化対象は *損益指標* であって分類精度ではない（accuracy が高くてもスプレッドで
負けうる）。第一目的は各 fold の validation シャープレシオの中央値（外れ値に頑健）。
取引回数が下限に満たない試行はペナルティで弾く。

依存を疎結合にするため、以下を呼び出し側から注入する:
- param_space(trial) -> dict          : 探索するハイパーパラメータ
- dataset_provider(params) -> (X,y,meta): params からデータセットを得る（固定でも可）
- model_factory(params) -> TradingModel : params からモデルを生成
"""
from typing import Callable

import numpy as np
import optuna

from ml.training.walk_forward import walk_forward_splits
from ml.training.evaluate import simulate_trades, DEFAULT_COST

# 取引回数が極端に少ない試行に与える大きな負のスコア
PENALTY = -1e9


def make_objective(
    param_space: Callable[[optuna.Trial], dict],
    dataset_provider: Callable[[dict], tuple],
    model_factory: Callable[[dict], object],
    *,
    n_splits: int = 4,
    embargo: int = 12,
    cost: float = DEFAULT_COST,
    min_trades: int = 20,
    threshold_key: str = "threshold",
) -> Callable[[optuna.Trial], float]:
    """Optuna に渡す objective(trial)->float を生成する。"""

    def objective(trial: optuna.Trial) -> float:
        params = param_space(trial)
        X, y, meta = dataset_provider(params)
        n = len(y)
        splits = walk_forward_splits(n, n_splits, embargo)
        threshold = params[threshold_key]

        sharpes: list[float] = []
        total_trades = 0
        for step, (train_idx, valid_idx) in enumerate(splits):
            model = model_factory(params)
            model.fit(_subset(X, train_idx), y[train_idx], params)
            proba = model.predict_proba(_subset(X, valid_idx))
            res = simulate_trades(
                proba, meta.iloc[valid_idx], threshold=threshold, cost=cost
            )
            sharpes.append(res["sharpe_ratio"])
            total_trades += res["n_trades"]

            # 途中経過を報告し、見込みの低い試行を pruner で早期終了
            trial.report(float(np.median(sharpes)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if total_trades < min_trades:
            return PENALTY  # 過少取引は評価不能としてペナルティ
        return float(np.median(sharpes))

    return objective


def _subset(X: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {tf: arr[idx] for tf, arr in X.items()}
