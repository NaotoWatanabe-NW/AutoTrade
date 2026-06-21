"""暗号資産で既存システム（GRU + triple-barrier + 較正 + EV）をそのまま検証する。

FX で作った弱い方向エッジ(的中~54%)が、コストの相対的に軽いクリプトで net 黒字に
なるか（損益分岐の的中率を超えるか）を walk-forward で測る。データは Binance、
それ以外（build_dataset/モデル/walk-forward/EV）は FX と同一コードを流用。

クリプトの往復コスト目安: 先物テイカー≈0.08%、現物テイカー≈0.15-0.2%。複数コストで感度を見る。
"""
import numpy as np

from ml.dataset import build_dataset
from ml.model.torch_model import TorchMultiScaleModel
from ml.training.walk_forward import walk_forward_splits
from ml.training.evaluate import simulate_trades_detailed
from ml.calibration import apply_temperature, fit_temperature
from ml.ev_decision import simulate_ev
from ml.train_simulate import DEFAULT_PARAMS, _skill_metrics

# H1基準のマルチスケール（FX代理と同形）。クリプトの高ボラに k×ATR で自動適応。
BASE = "H1"
WINDOW = {"H1": 48, "H4": 24, "D1": 20}
LABEL = {"k": 1.5, "H": 24}  # 24 H1バー = 1日保有

# 往復コスト候補（価格割合）: 先物 / 現物(割引) / 現物(満額)
COSTS = (0.0008, 0.0015, 0.0020)


def attach_funding(data: dict, funding) -> dict:
    """各時間足の OHLCV に Funding 列を因果的(ffill)に付与する。"""
    out = {}
    for g, df in data.items():
        df = df.copy()
        if len(funding):
            df["Funding"] = funding.reindex(df.index, method="ffill").fillna(0.0)
        else:
            df["Funding"] = 0.0
        out[g] = df
    return out


def _eval_walkforward(X, y, meta, splits, *, costs, fixed_threshold, n_models, device):
    """walk-forward で GRU+較正+EV を評価し、AUC とコスト別 fixed/EV 指標を返す。"""
    aucs, fixed_by_cost, ev_by_cost = [], {c: [] for c in costs}, {c: [] for c in costs}
    for tr, va in splits:
        cut = int(len(tr) * 0.85)
        ptr, cal = tr[:cut], tr[cut + LABEL["H"]:]
        if len(cal) < 50:
            ptr, cal = tr[:int(len(tr) * 0.8)], tr[int(len(tr) * 0.8):]
        model = TorchMultiScaleModel(device=device, seed=42, n_models=n_models)
        model.fit({tf: X[tf][ptr] for tf in X}, y[ptr], DEFAULT_PARAMS)
        T = fit_temperature(model.predict_proba({tf: X[tf][cal] for tf in X}), y[cal])
        proba = model.predict_proba({tf: X[tf][va] for tf in X})
        proba_c = apply_temperature(proba, T)
        meta_va = meta.iloc[va]
        aucs.append(_skill_metrics(proba, y[va])["auc"])
        for c in costs:
            fixed_by_cost[c].append(
                simulate_trades_detailed(proba, meta_va, threshold=fixed_threshold, cost=c)["metrics"])
            ev_by_cost[c].append(simulate_ev(proba_c, meta_va, cost=c)["metrics"])
    return {"aucs": aucs, "fixed": fixed_by_cost, "ev": ev_by_cost}


def _summary_line(label, store, costs):
    for c in costs:
        rets = [m["total_return_pct"] for m in store[c]]
        pfs = [m["profit_factor"] for m in store[c]]
        npos = sum(1 for x in rets if x > 0)
        print(f"    {label:<10} | {c*1e4:4.0f}bp | {npos:>2}/{len(rets)} | "
              f"{np.median(pfs):7.2f} | {np.mean(rets):+.2f}")


def run_crypto_features_test(
    *, symbol: str = "BTCUSDT", days: int = 1460, base: str = "H4",
    window: dict | None = None, label: dict | None = None, stride: int = 2,
    n_splits: int = 6, n_models: int = 1, fixed_threshold: float = 0.55,
    costs: tuple[float, ...] = COSTS, device: str | None = None,
) -> dict:
    """価格のみ vs ＋クリプト固有特徴(テイカー比/ファンディング) を同条件で比較する。

    コスト経済の良い H4 基準（値幅大→損益分岐が下がる）で、固有特徴が AUC/黒字を
    上げるかを walk-forward で測る。
    """
    global WINDOW, LABEL
    window = window or {"H4": 48, "D1": 30}
    label = label or {"k": 1.5, "H": 12}
    WINDOW, LABEL = window, label  # 共有ヘルパーが参照
    from ml.data.binance_client import fetch_funding, load_binance_multiscale
    from datetime import datetime, timezone, timedelta

    print(f"[1/4] {symbol} Binance {tuple(window)} + funding 取得 (days={days}) ...")
    data = load_binance_multiscale(symbol, tuple(window), days=days)
    end = datetime.now(timezone.utc)
    funding = fetch_funding(symbol, end - timedelta(days=days), end)
    data = attach_funding(data, funding)
    for g, df in data.items():
        print(f"    {g}: {len(df)} bars  funding非ゼロ={int((df['Funding']!=0).sum())}")

    variants = [
        ("価格のみ", {"norm_window": 100, "enriched": False}),
        ("＋固有", {"norm_window": 100, "enriched": False, "crypto": True}),
    ]
    results = {}
    splits = None
    for name, fk in variants:
        X, y, meta = build_dataset(data, window, label, base=base, feature_kwargs=fk, stride=stride)
        if splits is None:
            splits = walk_forward_splits(len(y), n_splits, embargo=label["H"])
            b_med = float(((meta["upper"] - meta["entry_price"]) / meta["entry_price"]).median())
            print(f"[2/4] samples={len(y)}  feat={X[base].shape[2]}  folds={len(splits)}  "
                  f"バリアb={b_med*100:.2f}% → 損益分岐 "
                  + ", ".join(f"{c*1e4:.0f}bp={50+c/(2*b_med)*100:.1f}%" for c in costs))
        print(f"[3/4] {name}: walk-forward 評価 (feat={X[base].shape[2]}) ...")
        results[name] = _eval_walkforward(
            X, y, meta, splits, costs=costs, fixed_threshold=fixed_threshold,
            n_models=n_models, device=device)

    print("\n[4/4] === 価格のみ vs ＋クリプト固有特徴 (H4基準) ===")
    for name in results:
        print(f"    [{name}] AUC中央={np.median(results[name]['aucs']):.3f}")
    print("    手法       | コスト | 黒字fold| PF中央 | 平均ret%")
    print("    -----------+--------+--------+--------+---------")
    for name in results:
        _summary_line(f"{name}/固定", results[name]["fixed"], costs)
        _summary_line(f"{name}/EV", results[name]["ev"], costs)
    print("    判定: ＋固有で AUC が上がり、いずれかのコストで黒字fold過半・PF中央>1 なら、"
          "クリプト固有情報に方向エッジあり。")
    return results


def run_crypto_direction(
    *, symbol: str = "BTCUSDT", days: int = 1460, stride: int = 6,
    n_splits: int = 6, n_models: int = 1, fixed_threshold: float = 0.55,
    costs: tuple[float, ...] = COSTS, device: str | None = None,
) -> dict:
    """Binance データで GRU 方向モデルを walk-forward 評価し、コスト感度を見る。

    各 fold: 学習末尾を較正用に取り分け→GRU学習→温度較正→検証期間で
    「固定しきい値」と「EV(較正後)」を複数コストで評価。
    """
    from ml.data.binance_client import load_binance_multiscale

    print(f"[1/3] {symbol} Binance {tuple(WINDOW)} 取得 (days={days}) ...")
    data = load_binance_multiscale(symbol, tuple(WINDOW), days=days)
    for g, df in data.items():
        print(f"    {g}: {len(df)} bars  {df.index.min()} 〜 {df.index.max()}")

    print(f"[2/3] dataset 構築 (base={BASE}, k={LABEL['k']}, H={LABEL['H']}, stride={stride}) ...")
    X, y, meta = build_dataset(data, WINDOW, LABEL, base=BASE,
                               feature_kwargs={"norm_window": 100, "enriched": False}, stride=stride)
    n = len(y)
    dist = np.bincount(y + 1, minlength=3).tolist()
    splits = walk_forward_splits(n, n_splits, embargo=LABEL["H"])
    print(f"    samples={n}  label[-1/0/+1]={dist}  folds={len(splits)}")

    # barrier_ret 中央値から損益分岐の的中率を提示
    b_med = float(((meta["upper"] - meta["entry_price"]) / meta["entry_price"]).median())
    print(f"    バリア中央値 b={b_med*100:.2f}%  → 損益分岐の必要的中率(各コスト): "
          + ", ".join(f"{c*1e4:.0f}bp={50+ c/(2*b_med)*100:.1f}%" for c in costs))

    print(f"[3/3] walk-forward {len(splits)} folds: GRU + 較正 + EV ...")
    aucs = []
    fixed_by_cost = {c: [] for c in costs}
    ev_by_cost = {c: [] for c in costs}
    for i, (tr, va) in enumerate(splits, 1):
        cut = int(len(tr) * 0.85)
        ptr, cal = tr[:cut], tr[cut + LABEL["H"]:]
        if len(cal) < 50:
            ptr, cal = tr[:int(len(tr) * 0.8)], tr[int(len(tr) * 0.8):]
        model = TorchMultiScaleModel(device=device, seed=42, n_models=n_models)
        model.fit({tf: X[tf][ptr] for tf in X}, y[ptr], DEFAULT_PARAMS)
        T = fit_temperature(model.predict_proba({tf: X[tf][cal] for tf in X}), y[cal])
        proba = model.predict_proba({tf: X[tf][va] for tf in X})
        proba_c = apply_temperature(proba, T)
        meta_va = meta.iloc[va]
        auc = _skill_metrics(proba, y[va])["auc"]
        aucs.append(auc)
        line = f"    fold{i}: AUC={auc:.3f}"
        for c in costs:
            fx = simulate_trades_detailed(proba, meta_va, threshold=fixed_threshold, cost=c)["metrics"]
            ev = simulate_ev(proba_c, meta_va, cost=c)["metrics"]
            fixed_by_cost[c].append(fx)
            ev_by_cost[c].append(ev)
        c0 = costs[0]
        line += (f"  [cost{c0*1e4:.0f}bp] fixed PF{fixed_by_cost[c0][-1]['profit_factor']:.2f}/"
                 f"{fixed_by_cost[c0][-1]['total_return_pct']:+.0f}%"
                 f"  EV PF{ev_by_cost[c0][-1]['profit_factor']:.2f}/{ev_by_cost[c0][-1]['total_return_pct']:+.0f}%")
        print(line)

    print(f"\n=== {symbol} 方向モデル walk-forward 集計 (AUC中央値={np.median(aucs):.3f}) ===")
    print("    手法 | コスト | 黒字fold | PF中央値 | 平均return%")
    print("    -----+--------+----------+----------+-----------")
    for label, store in [("固定", fixed_by_cost), ("EV ", ev_by_cost)]:
        for c in costs:
            rets = [m["total_return_pct"] for m in store[c]]
            pfs = [m["profit_factor"] for m in store[c]]
            npos = sum(1 for x in rets if x > 0)
            print(f"    {label}  | {c*1e4:4.0f}bp | {npos:>2}/{len(rets)}    | "
                  f"{np.median(pfs):8.2f} | {np.mean(rets):+.2f}")
    print("    判定: AUC>0.52 かつ いずれかのコストで黒字fold過半・PF中央>1 なら、"
          "クリプトでは既存システムが機能（コストの壁を越える）。")
    return {"auc_median": float(np.median(aucs)), "fixed": fixed_by_cost, "ev": ev_by_cost}
