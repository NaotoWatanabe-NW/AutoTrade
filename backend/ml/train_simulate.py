"""ローカル学習 → モデル保存 → 保存済みモデルで取引シミュレーション。

口座不要。HistData のローカル M1 から本番ターゲット M5 を作り、
1) 古い期間で学習してモデルを artifacts/ に保存し、
2) 保存済みモデルを読み込み、未学習の新しい期間で out-of-sample のトレードを
   シミュレートして損益指標・建玉ログ・エクイティ曲線を出力する。

実行例:
    python -m ml.train_simulate                      # 学習→保存→シミュレーション
    python -m ml.train_simulate --simulate-only DIR  # 保存済みモデルで再シミュレーション
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import ARTIFACTS_DIR
from ml.dataset import build_dataset
from ml.model.torch_model import TorchMultiScaleModel
from ml.training.evaluate import DEFAULT_COST, simulate_trades_detailed

# 本番ターゲット M5 のマルチスケール構成（backtest_runner と同一）
BASE = "M5"
WINDOW = {"M5": 48, "M15": 48, "H1": 24}
LABEL = {"k": 1.0, "H": 24}  # バリア=1.0ATR, 最大保有 24本(=2時間)

# HPO なしの既定学習パラメータ（決定的・そこそこ取引が出る設定）
DEFAULT_PARAMS = {
    "hidden_dim": 48,
    "num_layers": 1,
    "dropout": 0.3,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "epochs": 12,
    "batch_size": 128,
    "threshold": 0.40,
}


def train_and_save(
    *,
    pair: str = "USD_JPY",
    days: int | None = 730,
    stride: int = 6,
    test_frac: float = 0.2,
    params: dict | None = None,
    n_models: int = 3,
    enriched: bool = False,
    device: str | None = None,
    save_dir: Path | str | None = None,
) -> Path:
    """学習用/検証用に時系列分割し、学習用でモデルを学習して保存する。

    保存物: model.pt（重み+構成）, config.json, test_X.npz, test_meta.parquet。
    返り値: 保存先ディレクトリ。
    """
    params = {**DEFAULT_PARAMS, **(params or {})}
    feature_kwargs = {"norm_window": 100, "enriched": enriched}
    save_dir = Path(save_dir) if save_dir else _new_run_dir(pair)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] {pair} HistData M1 → M5/M15/H1 (days={days}) ...")
    from ml.data.histdata_client import load_histdata_multiscale

    data = load_histdata_multiscale(pair, tuple(WINDOW), days=days)
    for g, df in data.items():
        print(f"    {g}: {len(df)} bars")

    print(f"[2/4] データセット構築 (stride={stride}, enriched={enriched}) ...")
    X, y, meta = build_dataset(
        data, WINDOW, LABEL, base=BASE, feature_kwargs=feature_kwargs, stride=stride
    )
    n = len(y)
    if n < 200:
        raise RuntimeError(f"サンプルが少なすぎます (n={n})。days/stride を見直してください。")

    embargo = LABEL["H"]
    cut = int(n * (1 - test_frac))
    train_idx = np.arange(0, cut)
    test_idx = np.arange(cut + embargo, n)
    dist = np.bincount(y[train_idx] + 1, minlength=3).tolist()
    print(f"    samples={n}  train={len(train_idx)}  test={len(test_idx)}  "
          f"features={X[BASE].shape[2]}  train_label[-1/0/+1]={dist}")

    print(f"[3/4] 学習中 (n_models={n_models}, device={device or 'auto'}) ...")
    model = TorchMultiScaleModel(device=device, seed=42, n_models=n_models)
    t0 = datetime.now()
    model.fit({tf: X[tf][train_idx] for tf in X}, y[train_idx], params)
    print(f"    学習完了 {(datetime.now() - t0).total_seconds():.1f}s")

    print(f"[4/4] 保存中 → {save_dir}")
    model.save(save_dir / "model.pt")
    np.savez(save_dir / "test_X.npz", **{tf: X[tf][test_idx] for tf in X})
    meta.iloc[test_idx].to_parquet(save_dir / "test_meta.parquet")

    config = {
        "pair": pair, "base": BASE, "window": WINDOW, "label": LABEL,
        "feature_kwargs": feature_kwargs, "stride": stride, "days": days,
        "params": params, "n_models": n_models, "cost": DEFAULT_COST,
        "test_frac": test_frac, "embargo": embargo,
        "n_train": len(train_idx), "n_test": len(test_idx),
        "test_start": str(meta.index[test_idx[0]]) if len(test_idx) else None,
        "test_end": str(meta.index[-1]) if len(test_idx) else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (save_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    return save_dir


def simulate_saved(
    save_dir: Path | str,
    *,
    threshold: float | None = None,
    device: str | None = None,
) -> dict:
    """保存済みモデルを読み込み、保存済みテスト期間でトレードをシミュレートする。

    建玉ログ(trades.csv) / エクイティ曲線(equity.csv, equity.png) を保存し、
    損益指標としきい値感度を表示する。返り値は設定しきい値での指標 dict。
    """
    save_dir = Path(save_dir)
    config = json.loads((save_dir / "config.json").read_text())
    cost = config["cost"]
    thr = threshold if threshold is not None else config["params"]["threshold"]

    model = TorchMultiScaleModel.load(save_dir / "model.pt", device=device)
    npz = np.load(save_dir / "test_X.npz")
    X_test = {tf: npz[tf] for tf in npz.files}
    meta_test = pd.read_parquet(save_dir / "test_meta.parquet")

    proba = model.predict_proba(X_test)

    print(f"\n=== シミュレーション ({config['pair']} {config['base']}) ===")
    print(f"    テスト期間: {config.get('test_start')} → {config.get('test_end')}  "
          f"({len(meta_test)} サンプル / コスト={cost:.5f}/取引)")

    _print_threshold_sweep(proba, meta_test, cost)

    detail = simulate_trades_detailed(proba, meta_test, threshold=thr, cost=cost)
    m = detail["metrics"]
    print(f"\n    [設定しきい値 {thr:.2f}] "
          f"return={m['total_return_pct']:.2f}%  sharpe={m['sharpe_ratio']:.2f}  "
          f"maxDD={m['max_drawdown_pct']:.2f}%  win={m['win_rate_pct']:.1f}%  "
          f"PF={m['profit_factor']:.2f}  trades={m['n_trades']}")

    _save_outputs(save_dir, detail, thr)
    return m


def run_train_and_simulate(
    *,
    days: int | None = 730,
    stride: int = 6,
    n_models: int = 3,
    enriched: bool = False,
    device: str | None = None,
) -> dict:
    """学習→保存→保存済みモデルでシミュレーションを一気通貫で実行する。"""
    save_dir = train_and_save(
        days=days, stride=stride, n_models=n_models, enriched=enriched, device=device
    )
    return simulate_saved(save_dir, device=device)


def run_walkforward_robustness(
    *,
    k: float = 4.0,
    horizon: int = 48,
    days: int | None = None,
    stride: int = 6,
    n_splits: int = 6,
    n_models: int = 1,
    thresholds: tuple[float, ...] = (0.50, 0.55),
    enriched: bool = False,
    device: str | None = None,
    pair: str = "USD_JPY",
) -> list[dict]:
    """グローバル固定パラメータの戦略を複数期間 walk-forward で評価し頑健性を見る。

    expanding window で n_splits 個の out-of-sample 期間を順に検証する。各 fold で
    一次GRUを学習→検証期間を固定しきい値でシミュレート。fold 間で PF/勝率がどれだけ
    安定しているか（=エッジが特定期間の偶然でないか）を確認する。
    """
    from ml.data.histdata_client import load_histdata_multiscale
    from ml.training.walk_forward import walk_forward_splits

    feature_kwargs = {"norm_window": 100, "enriched": enriched}
    cost = DEFAULT_COST
    print(f"[1/2] {pair} M5 (days={days or 'all'}) → dataset (k={k}, H={horizon}, stride={stride}) ...")
    data = load_histdata_multiscale(pair, tuple(WINDOW), days=days)
    X, y, meta = build_dataset(
        data, WINDOW, {"k": k, "H": horizon}, base=BASE,
        feature_kwargs=feature_kwargs, stride=stride,
    )
    n = len(y)
    splits = walk_forward_splits(n, n_splits, embargo=horizon)
    print(f"    samples={n}  folds={len(splits)}  期間 {meta.index[0].date()} 〜 {meta.index[-1].date()}")

    print(f"[2/2] fold 毎に一次GRU学習→検証 (n_models={n_models}, device={device or 'auto'}) ...")
    rows = []
    for i, (tr, va) in enumerate(splits, 1):
        model = TorchMultiScaleModel(device=device, seed=42, n_models=n_models)
        model.fit({tf: X[tf][tr] for tf in X}, y[tr], DEFAULT_PARAMS)
        proba = model.predict_proba({tf: X[tf][va] for tf in X})
        auc = _skill_metrics(proba, y[va])["auc"]
        per_thr = {
            thr: simulate_trades_detailed(proba, meta.iloc[va], threshold=thr, cost=cost)["metrics"]
            for thr in thresholds
        }
        start, end = meta.index[va[0]].date(), meta.index[va[-1]].date()
        rows.append({"fold": i, "start": start, "end": end, "auc": auc, "per_thr": per_thr})
        msg = "  ".join(f"thr{thr}:PF{per_thr[thr]['profit_factor']:.2f}/{per_thr[thr]['total_return_pct']:+.1f}%"
                        for thr in thresholds)
        print(f"    fold{i} {start}〜{end}  AUC={auc:.3f}  {msg}")

    print(f"\n=== walk-forward 頑健性 (k={k}, {len(splits)} folds, cost={cost:.5f}) ===")
    for thr in thresholds:
        pfs = [r["per_thr"][thr]["profit_factor"] for r in rows]
        rets = [r["per_thr"][thr]["total_return_pct"] for r in rows]
        n_pos = sum(1 for x in rets if x > 0)
        print(f"    thr={thr}:  黒字fold {n_pos}/{len(rows)}  "
              f"PF中央値={np.median(pfs):.2f}  平均return={np.mean(rets):+.2f}%  "
              f"AUC中央値={np.median([r['auc'] for r in rows]):.3f}")
    print("    判定: 黒字foldが過半 & PF中央値>1 で「期間に依らないエッジ」。"
          "バラつきが大きい/半分以上赤なら固定パラメータは不十分(レジーム依存)。")
    return rows


def run_barrier_sweep(
    *,
    ks: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0),
    horizon: int = 48,
    days: int | None = 730,
    stride: int = 6,
    n_models: int = 2,
    ref_threshold: float = 0.40,
    enriched: bool = False,
    device: str | None = None,
    pair: str = "USD_JPY",
) -> list[dict]:
    """バリア幅 k をスイープし、各 k で「予測精度」と「損益(グロス/ネット)」を併記する。

    切り分けの狙い:
    - AUC / dir_acc (コスト・しきい値非依存) … モデルに方向の予測力があるか。
    - grossPF (コスト0) vs netPF (実コスト) と損益分岐勝率 … コスト経済の問題か。
    AUC≈0.50・grossPF≈1.0 なら「予測力なし」(バリアを広げても無駄)。
    AUC>0.52・grossPF>1.0 で net だけ負けなら「コスト経済の問題」(k拡大が効く)。
    """
    from ml.data.histdata_client import load_histdata_multiscale

    feature_kwargs = {"norm_window": 100, "enriched": enriched}
    print(f"[load] {pair} HistData M5/M15/H1 (days={days}) ...")
    data = load_histdata_multiscale(pair, tuple(WINDOW), days=days)

    rows = []
    for k in ks:
        ds = build_dataset(
            data, WINDOW, {"k": k, "H": horizon}, base=BASE,
            feature_kwargs=feature_kwargs, stride=stride,
        )
        rows.append(_sweep_one(ds, k, horizon, n_models, ref_threshold, device))

    print(f"\n=== バリア幅スイープ ({pair} M5, H={horizon}, stride={stride}, "
          f"thr={ref_threshold}, cost={DEFAULT_COST:.5f}) ===")
    print("    予測力(コスト無関係)            |  損益経済")
    print("    k  | timeout% |  AUC  | 方向的中% | grossPF | gross% || netPF | net% | 損益分岐勝率 | trades")
    print("    ---+----------+-------+----------+---------+--------++-------+------+-------------+-------")
    for r in rows:
        print(f"    {r['k']:>3.1f} | {r['timeout_pct']:7.1f} | {r['auc']:.3f} | "
              f"{r['dir_acc_pct']:7.1f} | {r['gross_pf']:7.2f} | {r['gross_return_pct']:6.2f} || "
              f"{r['net_pf']:5.2f} | {r['net_return_pct']:5.1f} | {r['breakeven_win_pct']:11.1f} | "
              f"{r['n_trades']:5d}")
    print("\n    判定: AUC≈0.50 & grossPF≈1.0 → 予測力なし(k拡大は無効)。"
          "\n          AUC>0.52 & grossPF>1.0 で netだけ負け → コスト経済の問題(k拡大が有効)。")
    return rows


def run_meta_labeling(
    *,
    k: float = 4.0,
    horizon: int = 48,
    days: int | None = 730,
    stride: int = 6,
    n_models: int = 2,
    enriched: bool = False,
    device: str | None = None,
    pair: str = "USD_JPY",
) -> dict:
    """取引判断を二次ML(メタラベリング)で学習し、固定しきい値ルールと比較する。

    時系列3分割 A/B/C（embargo付き）:
      A=一次GRU学習 / B=AのOOS予測でメタラベル生成→二次RF学習 / C=評価。
    C 上で「一次 + 固定しきい値」と「一次 + 二次ML take判定」を同条件で比較する。
    """
    from sklearn.metrics import roc_auc_score
    from ml.data.histdata_client import load_histdata_multiscale
    from ml.dataset import feature_names
    from ml.meta_labeling import (
        build_meta_features, build_meta_labels, MetaLabeler, simulate_with_side,
    )

    feature_kwargs = {"norm_window": 100, "enriched": enriched}
    cost = DEFAULT_COST
    print(f"[1/4] {pair} M5 (days={days}) → dataset (k={k}, H={horizon}, stride={stride}) ...")
    data = load_histdata_multiscale(pair, tuple(WINDOW), days=days)
    X, y, meta = build_dataset(
        data, WINDOW, {"k": k, "H": horizon}, base=BASE,
        feature_kwargs=feature_kwargs, stride=stride,
    )
    n = len(y)
    emb = horizon
    a_end = int(n * 0.5)
    b_idx = np.arange(a_end + emb, int(n * 0.8))
    c_idx = np.arange(int(n * 0.8) + emb, n)
    a_idx = np.arange(0, a_end)
    print(f"    samples={n}  A(primary)={len(a_idx)}  B(meta)={len(b_idx)}  C(test)={len(c_idx)}")

    print(f"[2/4] 一次GRU 学習 (A, n_models={n_models}) ...")
    primary = TorchMultiScaleModel(device=device, seed=42, n_models=n_models)
    primary.fit({tf: X[tf][a_idx] for tf in X}, y[a_idx], DEFAULT_PARAMS)
    proba_b = primary.predict_proba({tf: X[tf][b_idx] for tf in X})
    proba_c = primary.predict_proba({tf: X[tf][c_idx] for tf in X})

    print("[3/4] 二次RF(メタ) 学習 (B の OOS予測からメタラベル) ...")
    ctx_b = X[BASE][b_idx][:, -1, :]   # 決定時点(最終足)の市場特徴
    ctx_c = X[BASE][c_idx][:, -1, :]
    Xm_b, side_b = build_meta_features(proba_b, context=ctx_b)
    ym_b = build_meta_labels(side_b, meta.iloc[b_idx], cost)
    metaclf = MetaLabeler().fit(Xm_b, ym_b)

    Xm_c, side_c = build_meta_features(proba_c, context=ctx_c)
    take_c = metaclf.take_proba(Xm_c)
    ym_c = build_meta_labels(side_c, meta.iloc[c_idx], cost)  # 評価用の真のtake品質

    meta_c = meta.iloc[c_idx]
    prim_auc = _skill_metrics(proba_c, y[c_idx])["auc"]
    meta_auc = roc_auc_score(ym_c, take_c) if len(np.unique(ym_c)) > 1 else float("nan")
    base_rate = float(ym_c.mean())  # C 期間で「取れば黒字」だった割合

    print(f"\n[4/4] === メタラベリング vs 固定しきい値 (block C, k={k} H={horizon}, cost={cost:.5f}) ===")
    print(f"    一次AUC(方向, C)={prim_auc:.3f}   二次AUC(take品質, C)={meta_auc:.3f}   "
          f"母数(取れば黒字)={base_rate*100:.1f}%")

    print("\n    [固定しきい値: 一次の確信度]  thr | netPF | net% | win% | trades")
    print("    ------------------------------+-----+-------+------+-------")
    for thr in (0.40, 0.50, 0.55):
        r = simulate_trades_detailed(proba_c, meta_c, threshold=thr, cost=cost)["metrics"]
        print(f"                                  {thr:.2f} | {r['profit_factor']:5.2f} | "
              f"{r['total_return_pct']:5.1f} | {r['win_rate_pct']:4.1f} | {r['n_trades']:5d}")

    print("\n    [メタML: 二次の take 確率]     thr | netPF | net% | win% | trades")
    print("    ------------------------------+-----+-------+------+-------")
    meta_rows = {}
    for thr in (0.50, 0.55, 0.60):
        d = simulate_with_side(side_c, take_c, meta_c, threshold=thr, cost=cost)["metrics"]
        meta_rows[thr] = d
        print(f"                                  {thr:.2f} | {d['profit_factor']:5.2f} | "
              f"{d['total_return_pct']:5.1f} | {d['win_rate_pct']:4.1f} | {d['n_trades']:5d}")

    names = BASE_META_NAMES + feature_names(feature_kwargs)
    imp = metaclf.feature_importances_
    if imp is not None:
        top = sorted(zip(names, imp), key=lambda t: -t[1])[:6]
        print("\n    二次モデルが効かせた特徴 (重要度上位): "
              + ", ".join(f"{nm}={v:.2f}" for nm, v in top))
    return {"primary_auc": prim_auc, "meta_auc": meta_auc, "meta": meta_rows}


BASE_META_NAMES = ["p_down", "p_flat", "p_up", "conf", "side"]


def run_ev_decision(
    *,
    k: float = 4.0,
    horizon: int = 48,
    days: int | None = None,
    stride: int = 6,
    n_splits: int = 6,
    n_models: int = 1,
    fixed_threshold: float = 0.55,
    ev_margin: float = 0.0,
    enriched: bool = False,
    device: str | None = None,
    pair: str = "USD_JPY",
) -> list[dict]:
    """固定しきい値 vs ボラ連動EV(較正前/後) を walk-forward で比較する。

    各 fold: 学習データの末尾を較正用に取り分け、一次GRU→温度T較正→検証期間で
    3方式を評価。EV判定は barrier=k*ATR とコストから「有効しきい値 cost/barrier」を
    ボラに応じて自動調整するため、低ボラ期の取りこぼし損失を構造的に抑える狙い。
    """
    from ml.data.histdata_client import load_histdata_multiscale
    from ml.training.walk_forward import walk_forward_splits
    from ml.calibration import apply_temperature, fit_temperature, nll
    from ml.ev_decision import barrier_ret, ev_and_side, simulate_ev

    feature_kwargs = {"norm_window": 100, "enriched": enriched}
    cost = DEFAULT_COST
    print(f"[1/2] {pair} M5 (days={days or 'all'}) → dataset (k={k}, H={horizon}, stride={stride}) ...")
    data = load_histdata_multiscale(pair, tuple(WINDOW), days=days)
    X, y, meta = build_dataset(
        data, WINDOW, {"k": k, "H": horizon}, base=BASE,
        feature_kwargs=feature_kwargs, stride=stride,
    )
    n = len(y)
    splits = walk_forward_splits(n, n_splits, embargo=horizon)
    print(f"[2/2] {len(splits)} folds: 一次GRU + 温度較正 + EV判定 (n_models={n_models}) ...")

    rows = []
    vol_take_lo, vol_take_hi = [], []  # ボラ別 EV採用フラグ（較正後）
    for i, (tr, va) in enumerate(splits, 1):
        cut = int(len(tr) * 0.85)
        ptr, cal = tr[:cut], tr[cut + horizon:]
        if len(cal) < 100:
            ptr, cal = tr[:int(len(tr) * 0.8)], tr[int(len(tr) * 0.8):]

        model = TorchMultiScaleModel(device=device, seed=42, n_models=n_models)
        model.fit({tf: X[tf][ptr] for tf in X}, y[ptr], DEFAULT_PARAMS)
        proba_cal = model.predict_proba({tf: X[tf][cal] for tf in X})
        T = fit_temperature(proba_cal, y[cal])

        proba = model.predict_proba({tf: X[tf][va] for tf in X})
        proba_c = apply_temperature(proba, T)
        meta_va = meta.iloc[va]

        fixed = simulate_trades_detailed(proba, meta_va, threshold=fixed_threshold, cost=cost)["metrics"]
        ev_u = simulate_ev(proba, meta_va, cost=cost, ev_margin=ev_margin)
        ev_c = simulate_ev(proba_c, meta_va, cost=cost, ev_margin=ev_margin)

        rows.append({"fold": i, "T": T,
                     "nll_gain": nll(proba, y[va]) - nll(proba_c, y[va]),
                     "fixed": fixed, "ev_u": ev_u["metrics"], "ev_c": ev_c["metrics"],
                     "rate_u": ev_u["trade_rate"], "rate_c": ev_c["trade_rate"]})

        # ボラ適応の診断: 較正後EVの採用率を ATR 中央値で低/高に分けて集計
        b = barrier_ret(meta_va)
        ev_c_arr, _ = ev_and_side(proba_c, b, cost)
        atr_pct = (meta_va["atr"] / meta_va["entry_price"]).to_numpy()
        med = np.median(atr_pct)
        vol_take_lo.append((ev_c_arr[atr_pct <= med] > ev_margin).mean())
        vol_take_hi.append((ev_c_arr[atr_pct > med] > ev_margin).mean())

        print(f"    fold{i}: T={T:.2f}  "
              f"fixedPF{fixed['profit_factor']:.2f}/{fixed['total_return_pct']:+.0f}%  "
              f"EV較正前PF{ev_u['metrics']['profit_factor']:.2f}/{ev_u['metrics']['total_return_pct']:+.0f}%  "
              f"EV較正後PF{ev_c['metrics']['profit_factor']:.2f}/{ev_c['metrics']['total_return_pct']:+.0f}%")

    print(f"\n=== Step2: 固定しきい値 vs ボラ連動EV ({len(rows)} folds, cost={cost:.5f}) ===")
    for label, key in [(f"固定thr{fixed_threshold}", "fixed"), ("EV(較正前)", "ev_u"), ("EV(較正後)", "ev_c")]:
        rets = [r[key]["total_return_pct"] for r in rows]
        pfs = [r[key]["profit_factor"] for r in rows]
        n_pos = sum(1 for x in rets if x > 0)
        print(f"    {label:<12}: 黒字fold {n_pos}/{len(rows)}  "
              f"PF中央値={np.median(pfs):.2f}  平均return={np.mean(rets):+.2f}%")
    print(f"\n    温度T中央値={np.median([r['T'] for r in rows]):.2f}"
          f"（>1=モデルは自信過剰→較正で抑制）  NLL改善平均={np.mean([r['nll_gain'] for r in rows]):+.4f}")
    print(f"    ボラ適応の確認: EV採用率 低ボラ={np.mean(vol_take_lo)*100:.0f}% < "
          f"高ボラ={np.mean(vol_take_hi)*100:.0f}%  → 低ボラほど自動で取引を絞れているか")
    return rows


def _sweep_one(dataset, k, horizon, n_models, ref_threshold, device) -> dict:
    X, y, meta = dataset
    n = len(y)
    embargo = horizon
    cut = int(n * 0.8)
    train_idx = np.arange(0, cut)
    test_idx = np.arange(cut + embargo, n)

    model = TorchMultiScaleModel(device=device, seed=42, n_models=n_models)
    model.fit({tf: X[tf][train_idx] for tf in X}, y[train_idx], DEFAULT_PARAMS)
    proba = model.predict_proba({tf: X[tf][test_idx] for tf in X})

    y_test = y[test_idx]
    meta_test = meta.iloc[test_idx]
    skill = _skill_metrics(proba, y_test)
    gross = simulate_trades_detailed(proba, meta_test, threshold=ref_threshold, cost=0.0)["metrics"]
    net = simulate_trades_detailed(proba, meta_test, threshold=ref_threshold, cost=DEFAULT_COST)["metrics"]

    barrier_ret = ((meta_test["upper"] - meta_test["entry_price"]) / meta_test["entry_price"])
    med_b = float(barrier_ret.median())
    breakeven = 0.5 + DEFAULT_COST / (2 * med_b) if med_b > 0 else float("nan")

    print(f"    [k={k}] samples={n} test={len(test_idx)} "
          f"AUC={skill['auc']:.3f} grossPF={gross['profit_factor']:.2f} netPF={net['profit_factor']:.2f}")
    return {
        "k": k, "horizon": horizon,
        "timeout_pct": float((y_test == 0).mean() * 100),
        "auc": skill["auc"], "dir_acc_pct": skill["dir_acc"] * 100,
        "gross_pf": gross["profit_factor"], "gross_return_pct": gross["total_return_pct"],
        "net_pf": net["profit_factor"], "net_return_pct": net["total_return_pct"],
        "breakeven_win_pct": breakeven * 100, "n_trades": net["n_trades"],
    }


def _skill_metrics(proba: np.ndarray, y: np.ndarray) -> dict:
    """コスト・しきい値に依存しない方向予測力。up(+1)/down(-1) の真ラベルのみで評価。

    dir_acc: p_up>p_down と真の上下が一致する割合（0.5=コイン）。
    auc: スコア(p_up-p_down)の up/down 識別 AUC（0.5=識別力なし）。
    """
    score = proba[:, 2] - proba[:, 0]  # p_up - p_down
    mask = y != 0
    if mask.sum() == 0:
        return {"dir_acc": float("nan"), "auc": float("nan")}
    true_up = (y[mask] == 1).astype(int)
    pred_up = (score[mask] > 0).astype(int)
    dir_acc = float((pred_up == true_up).mean())
    auc = float("nan")
    if true_up.min() != true_up.max():
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(true_up, score[mask]))
    return {"dir_acc": dir_acc, "auc": auc}


# --- internals -------------------------------------------------------------


def _print_threshold_sweep(proba, meta, cost) -> None:
    print("    しきい値感度:  thr |  return% | win% |  PF  | trades")
    print("                  -----+----------+------+------+-------")
    for thr in (0.36, 0.40, 0.45, 0.50, 0.55):
        d = simulate_trades_detailed(proba, meta, threshold=thr, cost=cost)["metrics"]
        print(f"                  {thr:.2f} | {d['total_return_pct']:8.2f} | "
              f"{d['win_rate_pct']:4.1f} | {d['profit_factor']:4.2f} | {d['n_trades']:5d}")


def _save_outputs(save_dir: Path, detail: dict, thr: float) -> None:
    trades = detail["trades"]
    equity = detail["equity"]
    trades.to_csv(save_dir / "trades.csv")
    equity.to_csv(save_dir / "equity.csv", header=["equity"])
    if equity.empty:
        print("    取引が無いためエクイティ曲線は出力しません（しきい値を下げてください）。")
        return
    _save_equity_png(save_dir / "equity.png", equity, thr)
    print(f"    出力: {save_dir}/trades.csv, equity.csv, equity.png")


def _save_equity_png(path: Path, equity: pd.Series, thr: float) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    cum_return_pct = (equity - 1.0) * 100.0
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(cum_return_pct.index, cum_return_pct.values, lw=1.2)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_title(f"Out-of-sample equity (threshold={thr:.2f})")
    ax.set_ylabel("cumulative return %")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _new_run_dir(pair: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return ARTIFACTS_DIR / f"{pair}_{stamp}"


if __name__ == "__main__":
    import sys

    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if len(sys.argv) >= 3 and sys.argv[1] == "--simulate-only":
        simulate_saved(sys.argv[2], device=dev)
    elif len(sys.argv) >= 2 and sys.argv[1] == "--sweep":
        run_barrier_sweep(device=dev)
    elif len(sys.argv) >= 2 and sys.argv[1] == "--meta":
        run_meta_labeling(device=dev)
    elif len(sys.argv) >= 2 and sys.argv[1] == "--walkforward":
        run_walkforward_robustness(device=dev)
    elif len(sys.argv) >= 2 and sys.argv[1] == "--ev":
        run_ev_decision(device=dev)
    else:
        run_train_and_simulate(device=dev)
