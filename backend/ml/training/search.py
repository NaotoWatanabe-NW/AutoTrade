"""Optuna によるハイパーパラメータ探索の実行 (spec_03)。

- MedianPruner で見込みの低い試行を早期打ち切り。
- study は SQLite に永続化し、中断・再開できる。
- seed 固定で再現性を確保。
- GPU を使う試行は VRAM 6GB の制約上 同時 1〜2 が現実的（n_jobs は CPU 前処理向け）。

成果物（ベストパラメータ・全試行）は ARTIFACTS_DIR に保存する。
"""
import json
from pathlib import Path
from typing import Callable

import optuna

from ml.config import ARTIFACTS_DIR


def run_search(
    objective: Callable[[optuna.Trial], float],
    *,
    n_trials: int,
    study_name: str = "fx_hpo",
    storage: str | None = None,
    n_jobs: int = 1,
    seed: int = 42,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> optuna.Study:
    """探索を実行し study を返す。storage 指定時は再開可能。"""
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=1)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
    )
    study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs)
    _save_results(study, artifacts_dir, study_name)
    return study


def _save_results(study: optuna.Study, artifacts_dir: Path, study_name: str) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    best = {
        "study_name": study_name,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "n_trials": len(study.trials),
    }
    (artifacts_dir / f"{study_name}_best.json").write_text(
        json.dumps(best, indent=2, default=str)
    )
    df = study.trials_dataframe()
    df.to_csv(artifacts_dir / f"{study_name}_trials.csv", index=False)
