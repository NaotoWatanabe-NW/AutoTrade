"""HPO の既定パラメータ空間 (spec_03 × spec_04)。

TorchMultiScaleModel のハイパーパラメータとエントリー確信度しきい値を探索する。
VRAM 6GB に収まる範囲に上限を設定（hidden/batch）。データ/ラベルのウィンドウや k/H を
探索対象にする場合は dataset_provider 側で params を解釈して再構築する。
"""
import optuna


def default_param_space(trial: optuna.Trial) -> dict:
    return {
        "hidden_dim": trial.suggest_int("hidden_dim", 16, 96),
        "num_layers": trial.suggest_int("num_layers", 1, 2),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 1e-3),
        "epochs": trial.suggest_int("epochs", 5, 30),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        "threshold": trial.suggest_float("threshold", 0.4, 0.7),
    }
