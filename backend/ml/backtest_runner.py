"""実データ(yfinance H1)でのエンドツーエンド・バックテスト実力検証。

口座が無いため M5 は取得できない。yfinance の H1 を基準に H4/D1 を作り、
マルチスケール入力 → triple-barrier → torch モデル → walk-forward HPO → 損益指標
までを実価格で通す。M5/本番より粗いが、パイプライン全体の実力の現実的な代理。

実行: python -m ml.backtest_runner
"""
from datetime import date, timedelta

import numpy as np
import optuna

from simulator.data_fetcher import fetch_ohlcv
from ml.dataset import build_dataset
from ml.model.torch_model import TorchMultiScaleModel
from ml.training.walk_forward import walk_forward_splits
from ml.training.evaluate import simulate_trades, DEFAULT_COST
from ml.training.objective import make_objective

optuna.logging.set_verbosity(optuna.logging.WARNING)

PAIR = "USD_JPY"
BASE = "H1"
WINDOW = {"H1": 48, "H4": 24, "D1": 20}
LABEL = {"k": 1.0, "H": 12}
FEATURE_KWARGS = {"norm_window": 100}
N_SPLITS = 4
EMBARGO = LABEL["H"]
COST = DEFAULT_COST  # 往復スプレッド/スリッページ近似（価格割合）


def load_yfinance_multiscale(pair: str = PAIR, days: int = 700) -> dict:
    """yfinance H1 を取得し UTC に変換、H4/D1 にリサンプルして返す。"""
    end = date.today()
    start = end - timedelta(days=days)
    h1 = fetch_ohlcv(pair, "1h", start.isoformat(), end.isoformat())
    h1.index = h1.index.tz_convert("UTC")

    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    h4 = h1.resample("4h").agg(agg).dropna()
    d1 = h1.resample("1D").agg(agg).dropna()
    return {"H1": h1, "H4": h4, "D1": d1}


def _param_space(trial: optuna.Trial) -> dict:
    return {
        "hidden_dim": trial.suggest_categorical("hidden_dim", [24, 48, 64]),
        "num_layers": trial.suggest_int("num_layers", 1, 2),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        "lr": trial.suggest_float("lr", 5e-4, 5e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 1e-3),
        "epochs": trial.suggest_categorical("epochs", [8, 12, 16]),
        "batch_size": trial.suggest_categorical("batch_size", [128, 256]),
        "threshold": trial.suggest_float("threshold", 0.40, 0.60),
    }


def _param_space_reg(trial: optuna.Trial) -> dict:
    """過学習対策の正則化重視空間: 小さいモデル・高dropout/weight_decay・低epochs。"""
    return {
        "hidden_dim": trial.suggest_categorical("hidden_dim", [16, 24, 32]),
        "num_layers": 1,  # 浅く固定
        "dropout": trial.suggest_float("dropout", 0.2, 0.6),
        "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-2, log=True),
        "epochs": trial.suggest_categorical("epochs", [5, 8, 12]),
        "batch_size": trial.suggest_categorical("batch_size", [128, 256]),
        "threshold": trial.suggest_float("threshold", 0.45, 0.65),
    }


def evaluate_params(dataset, params, *, device="cuda") -> list[dict]:
    """best params を各 fold の validation で評価し、指標 dict のリストを返す。"""
    X, y, meta = dataset
    splits = walk_forward_splits(len(y), N_SPLITS, EMBARGO)
    results = []
    for train_idx, valid_idx in splits:
        model = TorchMultiScaleModel(device=device, seed=42)
        model.fit({tf: X[tf][train_idx] for tf in X}, y[train_idx], params)
        proba = model.predict_proba({tf: X[tf][valid_idx] for tf in X})
        res = simulate_trades(proba, meta.iloc[valid_idx], threshold=params["threshold"], cost=COST)
        results.append(res)
    return results


def _subset(dataset, idx):
    X, y, meta = dataset
    return ({tf: X[tf][idx] for tf in X}, y[idx], meta.iloc[idx])


def run_holdout(
    dataset, *, feature_label: str, n_trials: int, device: str,
    param_space=_param_space, n_models: int = 1, embargo: int = EMBARGO,
) -> dict:
    """HPO 未見のホールドアウトで公正に評価する。

    サンプルを時系列で 80%(HPO) / 20%(holdout) に分割。境界に embargo を入れて
    ラベルの未来漏れを防ぐ。HPO は前半のみで walk-forward 探索し、best params で
    前半全体を学習 → 後半(holdout)で損益評価する。n_models>1 で最終評価をアンサンブル。
    """
    X, y, meta = dataset
    n = len(y)
    cut = int(n * 0.8)
    hpo_idx = np.arange(0, cut)
    holdout_idx = np.arange(cut + embargo, n)
    hpo_ds = _subset(dataset, hpo_idx)

    objective = make_objective(
        param_space, lambda p: hpo_ds,
        lambda p: TorchMultiScaleModel(device=device, seed=42),
        n_splits=N_SPLITS, embargo=embargo, cost=COST, min_trades=20,
    )
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=n_trials)

    # best params で前半全体を学習（アンサンブル）し、後半ホールドアウトで評価
    Xh, yh, _ = hpo_ds
    model = TorchMultiScaleModel(device=device, seed=42, n_models=n_models)
    model.fit(Xh, yh, study.best_params)
    Xo, _, meta_o = _subset(dataset, holdout_idx)
    proba = model.predict_proba(Xo)
    res = simulate_trades(proba, meta_o, threshold=study.best_params["threshold"], cost=COST)
    res["_label"] = feature_label
    res["_best_value"] = study.best_value
    res["_n_features"] = X[BASE].shape[2]
    res["_holdout_n"] = len(holdout_idx)
    return res


def run_comparison_reg(n_trials: int = 20, device: str = "cuda", n_models: int = 3) -> None:
    """過学習対策版: 正則化重視HPO + シードアンサンブルで baseline/enriched をホールドアウト比較。"""
    print(f"[1/3] {PAIR} H1 取得 + リサンプル ...")
    data = load_yfinance_multiscale()

    variants = [
        ("base+reg+ens(10)", {"norm_window": 100, "enriched": False}),
        ("enr+reg+ens(20)", {"norm_window": 100, "enriched": True}),
    ]
    rows = []
    for label, fk in variants:
        print(f"[2/3] {label}: 構築 + 正則化HPO({n_trials}) + {n_models}seedアンサンブル + ホールドアウト ...")
        ds = build_dataset(data, WINDOW, LABEL, base=BASE, feature_kwargs=fk)
        rows.append(run_holdout(
            ds, feature_label=label, n_trials=n_trials, device=device,
            param_space=_param_space_reg, n_models=n_models,
        ))

    print("\n[3/3] ホールドアウト（HPO 未見・out-of-sample）比較 — 過学習対策版")
    print("    variant           | feat | HPO sharpe | return% | sharpe | maxDD% | win% |  PF  | trades")
    print("    ------------------+------+------------+---------+--------+--------+------+------+-------")
    for r in rows:
        print(f"    {r['_label']:<17} | {r['_n_features']:>4} | {r['_best_value']:>10.2f} | "
              f"{r['total_return_pct']:7.2f} | {r['sharpe_ratio']:6.2f} | {r['max_drawdown_pct']:6.2f} | "
              f"{r['win_rate_pct']:4.1f} | {r['profit_factor']:4.2f} | {r['n_trades']:5d}")
    print(f"\n    holdout ≈ {rows[0]['_holdout_n']} 件 / コスト={COST:.5f}/取引 / yfinance H1 代理")
    print(f"    対策: 小モデル+高dropout/weight_decay+低epochs+{n_models}seedアンサンブル。前回enriched(PF0.90)との比較で過学習が減ったか確認。")


def run_comparison(n_trials: int = 10, device: str = "cuda") -> None:
    """baseline(10特徴) と enriched(20特徴) を同一ホールドアウトで比較する。"""
    print(f"[1/3] {PAIR} H1 取得 + リサンプル ...")
    data = load_yfinance_multiscale()

    variants = [
        ("baseline(10)", {"norm_window": 100, "enriched": False}),
        ("enriched(20)", {"norm_window": 100, "enriched": True}),
    ]
    rows = []
    for label, fk in variants:
        print(f"[2/3] {label}: データセット構築 + HPO({n_trials} trials) + ホールドアウト評価 ...")
        ds = build_dataset(data, WINDOW, LABEL, base=BASE, feature_kwargs=fk)
        print(f"        samples={len(ds[1])}, features={ds[0][BASE].shape[2]}")
        rows.append(run_holdout(ds, feature_label=label, n_trials=n_trials, device=device))

    print("\n[3/3] ホールドアウト（HPO 未見・out-of-sample）比較")
    print("    variant      | feat | HPO sharpe | return% | sharpe | maxDD% | win% |  PF  | trades")
    print("    -------------+------+------------+---------+--------+--------+------+------+-------")
    for r in rows:
        print(f"    {r['_label']:<12} | {r['_n_features']:>4} | {r['_best_value']:>10.2f} | "
              f"{r['total_return_pct']:7.2f} | {r['sharpe_ratio']:6.2f} | {r['max_drawdown_pct']:6.2f} | "
              f"{r['win_rate_pct']:4.1f} | {r['profit_factor']:4.2f} | {r['n_trades']:5d}")
    print(f"\n    holdout サンプル数 ≈ {rows[0]['_holdout_n']} / コスト={COST:.5f}/取引 / yfinance H1 代理")
    print("    この数値は HPO が一度も見ていない期間での評価 → ベースラインより上振れバイアスが小さい。")


# --- 本番ターゲット (OANDA M5) 検証 --------------------------------------

M5_BASE = "M5"
M5_WINDOW = {"M5": 48, "M15": 48, "H1": 24}
M5_LABEL = {"k": 1.0, "H": 24}  # H は M5 本数（24本=2時間）


def check_oanda_connection(pair: str = PAIR):
    """OANDA 認証と疎通の簡易チェック。直近2日の M5 を少量取得して表示する。

    口座開設後 .env に OANDA_API_KEY/OANDA_ACCOUNT_ID を設定してから実行すること。
    """
    from datetime import datetime, timezone, timedelta
    from ml.data.oanda_client import fetch_candles

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=2)
    df = fetch_candles(pair, "M5", start, end)
    print(f"OANDA M5 {pair}: {len(df)} bars  {df.index.min()} -> {df.index.max()}")
    print(df.tail(3))
    return df


def load_oanda_multiscale(pair: str = PAIR, days: int = 365) -> dict:
    """OANDA から M5/M15/H1 をネイティブ取得（Parquet キャッシュ付き）。"""
    from datetime import datetime, timezone, timedelta
    from ml.data import ohlcv_repository
    from ml.data.oanda_client import fetch_candles

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    data = {}
    for g in ("M5", "M15", "H1"):
        data[g] = ohlcv_repository.get_ohlcv(pair, g, start, end, fetcher=fetch_candles)
    return data


def run_comparison_m5(n_trials: int = 20, device: str = "cuda", n_models: int = 3, days: int = 365) -> None:
    """本番ターゲット M5（OANDA 実データ）で baseline/enriched をホールドアウト比較する。

    口座と .env 認証情報が必要。yfinance H1 代理ではなく本番頻度での「本当の実力」を測る。
    """
    print(f"[1/3] {PAIR} M5/M15/H1 を OANDA から取得中 (days={days}) ...")
    data = load_oanda_multiscale(days=days)
    for g, df in data.items():
        print(f"    {g}: {len(df)} bars")

    variants = [
        ("base+reg+ens(10)", {"norm_window": 100, "enriched": False}),
        ("enr+reg+ens(20)", {"norm_window": 100, "enriched": True}),
    ]
    embargo = M5_LABEL["H"]
    rows = []
    for label, fk in variants:
        print(f"[2/3] {label}: 構築 + 正則化HPO({n_trials}) + {n_models}seedアンサンブル + ホールドアウト ...")
        ds = build_dataset(data, M5_WINDOW, M5_LABEL, base=M5_BASE, feature_kwargs=fk)
        print(f"        samples={len(ds[1])}, features={ds[0][M5_BASE].shape[2]}")
        rows.append(run_holdout(
            ds, feature_label=label, n_trials=n_trials, device=device,
            param_space=_param_space_reg, n_models=n_models, embargo=embargo,
        ))

    print("\n[3/3] ホールドアウト（HPO 未見・out-of-sample）比較 — 本番 M5")
    print("    variant           | feat | HPO sharpe | return% | sharpe | maxDD% | win% |  PF  | trades")
    print("    ------------------+------+------------+---------+--------+--------+------+------+-------")
    for r in rows:
        print(f"    {r['_label']:<17} | {r['_n_features']:>4} | {r['_best_value']:>10.2f} | "
              f"{r['total_return_pct']:7.2f} | {r['sharpe_ratio']:6.2f} | {r['max_drawdown_pct']:6.2f} | "
              f"{r['win_rate_pct']:4.1f} | {r['profit_factor']:4.2f} | {r['n_trades']:5d}")
    print(f"\n    holdout ≈ {rows[0]['_holdout_n']} 件 / コスト={COST:.5f}/取引 / OANDA M5 本番ターゲット")


# --- 本番ターゲット M5 (HistData ローカル M1 → 口座不要) -------------------

def run_comparison_histdata(
    n_trials: int = 20,
    device: str = "cuda",
    n_models: int = 3,
    days: int | None = 365,
    stride: int = 6,
    pair: str = PAIR,
) -> None:
    """HistData のローカル M1 から M5/M15/H1 を作り、本番周波数でホールドアウト比較する。

    OANDA 口座が無くても本番ターゲット M5 の「本当の実力」を測れる。M5 は本数が
    膨大なため stride でアンカーを間引く（既定 6=30分ごと。重複ラベルの自己相関も減る）。
    days=None で全期間。
    """
    from ml.data.histdata_client import load_histdata_multiscale

    print(f"[1/3] {pair} M1(HistData) 読み込み → M5/M15/H1 リサンプル (days={days}) ...")
    data = load_histdata_multiscale(pair, ("M5", "M15", "H1"), days=days)
    for g, df in data.items():
        span = f"{df.index.min()} -> {df.index.max()}" if len(df) else "(empty)"
        print(f"    {g}: {len(df)} bars  {span}")

    variants = [
        ("base+reg+ens(10)", {"norm_window": 100, "enriched": False}),
        ("enr+reg+ens(20)", {"norm_window": 100, "enriched": True}),
    ]
    embargo = M5_LABEL["H"]
    rows = []
    for label, fk in variants:
        print(f"[2/3] {label}: 構築(stride={stride}) + 正則化HPO({n_trials}) "
              f"+ {n_models}seedアンサンブル + ホールドアウト ...")
        ds = build_dataset(data, M5_WINDOW, M5_LABEL, base=M5_BASE, feature_kwargs=fk, stride=stride)
        print(f"        samples={len(ds[1])}, features={ds[0][M5_BASE].shape[2]}")
        rows.append(run_holdout(
            ds, feature_label=label, n_trials=n_trials, device=device,
            param_space=_param_space_reg, n_models=n_models, embargo=embargo,
        ))

    print("\n[3/3] ホールドアウト（HPO 未見・out-of-sample）比較 — 本番 M5 (HistData)")
    print("    variant           | feat | HPO sharpe | return% | sharpe | maxDD% | win% |  PF  | trades")
    print("    ------------------+------+------------+---------+--------+--------+------+------+-------")
    for r in rows:
        print(f"    {r['_label']:<17} | {r['_n_features']:>4} | {r['_best_value']:>10.2f} | "
              f"{r['total_return_pct']:7.2f} | {r['sharpe_ratio']:6.2f} | {r['max_drawdown_pct']:6.2f} | "
              f"{r['win_rate_pct']:4.1f} | {r['profit_factor']:4.2f} | {r['n_trades']:5d}")
    print(f"\n    holdout ≈ {rows[0]['_holdout_n']} 件 / コスト={COST:.5f}/取引 / HistData M5 (口座不要)")


def run(n_trials: int = 12, device: str = "cuda") -> None:
    print(f"[1/4] {PAIR} H1 を取得中 ...")
    data = load_yfinance_multiscale()
    for tf, df in data.items():
        print(f"    {tf}: {len(df)} bars  {df.index.min()} -> {df.index.max()}")

    print("[2/4] データセット構築中 (triple-barrier ラベリング) ...")
    X, y, meta = build_dataset(data, WINDOW, LABEL, base=BASE, feature_kwargs=FEATURE_KWARGS)
    dist = np.bincount(y + 1, minlength=3)
    print(f"    samples: {len(y)}  label[-1/0/+1] = {dist.tolist()}  features={X[BASE].shape[2]}")

    print(f"[3/4] walk-forward HPO 実行中 (n_trials={n_trials}, splits={N_SPLITS}, device={device}) ...")
    objective = make_objective(
        _param_space, lambda p: (X, y, meta),
        lambda p: TorchMultiScaleModel(device=device, seed=42),
        n_splits=N_SPLITS, embargo=EMBARGO, cost=COST, min_trades=20,
    )
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=n_trials)

    print("[4/4] ベストパラメータで fold 別 検証指標を集計 ...")
    print(f"\n    best median sharpe = {study.best_value:.3f}")
    print(f"    best params = {study.best_params}")

    folds = evaluate_params((X, y, meta), study.best_params, device=device)
    print("\n    fold |  return% | sharpe | maxDD% | win% |   PF  | trades")
    print("    -----+----------+--------+--------+------+-------+-------")
    for i, r in enumerate(folds, 1):
        print(f"     {i}   | {r['total_return_pct']:8.2f} | {r['sharpe_ratio']:6.2f} | "
              f"{r['max_drawdown_pct']:6.2f} | {r['win_rate_pct']:4.1f} | "
              f"{r['profit_factor']:5.2f} | {r['n_trades']:5d}")

    avg = lambda key: float(np.mean([r[key] for r in folds]))
    tot_trades = sum(r["n_trades"] for r in folds)
    print("    -----+----------+--------+--------+------+-------+-------")
    print(f"    mean | {avg('total_return_pct'):8.2f} | {avg('sharpe_ratio'):6.2f} | "
          f"{avg('max_drawdown_pct'):6.2f} | {avg('win_rate_pct'):4.1f} | "
          f"{avg('profit_factor'):5.2f} | {tot_trades:5d}")
    print("\n    注: yfinance H1 ベース（本番は M5）。コスト={:.5f}/取引。検証は walk-forward の out-of-sample。".format(COST))


if __name__ == "__main__":
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_comparison_reg(device=dev)
