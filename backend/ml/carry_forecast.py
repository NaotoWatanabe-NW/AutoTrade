"""キャリー予測 ML ＋ 動的レバレッジ（キャリー加重ブックの精緻化）。

現状の加重は「直近ファンディング比例」（＝持続性ベースライン）。これを：
- 将来ファンディングを予測する**クロスセクション ML**でコイン選択/加重を精緻化、
- **ボラ連動の動的レバレッジ**で高ボラ局面の尾リスクを抑制、
できるか検証する。判定は「ML予測が trailing ベースラインを OOS で上回るか」「予測加重
ブックが trailing 加重ブックを上回るか」。

リーク防止: 特徴量はバー t まで、ターゲット（将来ファンディング平均）は (t, t+H]。
walk-forward（時間で学習→予測）。
"""
import numpy as np
import pandas as pd

from ml.carry import PERIODS_PER_YEAR, backtest_realistic, load_carry_data, _net_metrics


def coin_frame(df: pd.DataFrame, *, horizon: int = 3, leverage: float = 3.0) -> pd.DataFrame:
    """1コインの因果的特徴量 + 将来ファンディング目的変数 + 実現キャリー net を返す。"""
    f = df["funding"]
    ret = df["perp"].pct_change()
    out = pd.DataFrame(index=df.index)
    out["fund"] = f
    out["fund_ma3"] = f.rolling(3).mean()
    out["fund_ma9"] = f.rolling(9).mean()
    out["fund_ma27"] = f.rolling(27).mean()
    out["fund_std9"] = f.rolling(9).std()
    out["ret3"] = df["perp"] / df["perp"].shift(3) - 1
    out["ret9"] = df["perp"] / df["perp"].shift(9) - 1
    out["rvol9"] = ret.rolling(9).std()
    out["basis"] = df["perp"] / df["spot"] - 1
    # ターゲット: 将来 horizon 本の平均ファンディング（これから収穫するキャリー）
    out["y_fwd"] = f.rolling(horizon).mean().shift(-horizon)
    # 実現キャリー net（常時保有・churnなし）
    out["net"] = backtest_realistic(df, leverage=leverage)["net"]
    out["trail"] = out["fund_ma9"]  # ベースライン予測子
    return out


FEATURES = ["fund", "fund_ma3", "fund_ma9", "fund_ma27", "fund_std9",
            "ret3", "ret9", "rvol9", "basis"]


def run_carry_forecast(
    symbols: tuple[str, ...] = (
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
        "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    ),
    days: int = 1460, horizon: int = 3, leverage: float = 3.0, n_splits: int = 6,
) -> dict:
    """ファンディング予測 ML を walk-forward 評価し、予測加重ブックを trailing 加重と比較。"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score
    from scipy.stats import spearmanr

    print(f"[1/4] {len(symbols)}銘柄 取得 + パネル構築 (horizon={horizon}, レバ{leverage:.0f}x) ...")
    frames = {}
    for sym in symbols:
        try:
            df = load_carry_data(sym, days)
            if len(df) >= 200:
                frames[sym] = coin_frame(df, horizon=horizon, leverage=leverage)
        except Exception as e:
            print(f"    {sym}: skip ({str(e)[:40]})")
    coins = list(frames)
    idx = sorted(set().union(*[f.index for f in frames.values()]))
    idx = pd.DatetimeIndex(idx)

    # (time, coin) の long 形式（学習用）と、予測/実現の wide 行列
    feat_mat = {c: frames[c].reindex(idx) for c in coins}
    y_wide = pd.DataFrame({c: feat_mat[c]["y_fwd"] for c in coins})
    net_wide = pd.DataFrame({c: feat_mat[c]["net"] for c in coins})
    trail_wide = pd.DataFrame({c: feat_mat[c]["trail"] for c in coins})

    print(f"[2/4] walk-forward {n_splits} folds で ML 予測 ...")
    times = idx
    start = int(len(times) * 0.4)
    block = max(1, (len(times) - start) // n_splits)
    pred_wide = pd.DataFrame(index=idx, columns=coins, dtype=float)
    for s in range(start, len(times), block):
        e = min(s + block, len(times))
        tr_t = times[:s]
        # 学習データ: 全コイン×t<s
        Xtr, ytr = [], []
        for c in coins:
            fr = feat_mat[c].loc[tr_t, FEATURES + ["y_fwd"]].dropna()
            if len(fr):
                Xtr.append(fr[FEATURES].to_numpy()); ytr.append(fr["y_fwd"].to_numpy())
        if not Xtr:
            continue
        model = HistGradientBoostingRegressor(max_depth=3, max_iter=300, learning_rate=0.05, l2_regularization=1.0)
        model.fit(np.vstack(Xtr), np.concatenate(ytr))
        for c in coins:
            fr = feat_mat[c].loc[times[s:e], FEATURES]
            ok = fr.notna().all(axis=1)
            if ok.any():
                pred_wide.loc[fr.index[ok], c] = model.predict(fr[ok].to_numpy())

    # --- 予測精度: ML vs trailing ベースライン -----------------------------
    mask = y_wide.notna() & pred_wide.notna() & trail_wide.notna()
    yv = y_wide.where(mask).stack().to_numpy()
    pv = pred_wide.where(mask).stack().to_numpy()
    tv = trail_wide.where(mask).stack().to_numpy()
    r2_ml = r2_score(yv, pv); r2_tr = r2_score(yv, tv)
    # cross-sectional rank-IC（各時刻でコインを順位付けできるか）
    def rank_ic(pred_df):
        ics = []
        for t in idx:
            p = pred_df.loc[t]; y = y_wide.loc[t]
            m = p.notna() & y.notna()
            if m.sum() >= 4:
                ic, _ = spearmanr(p[m], y[m])
                if np.isfinite(ic):
                    ics.append(ic)
        return float(np.mean(ics)) if ics else float("nan")
    ic_ml, ic_tr = rank_ic(pred_wide), rank_ic(trail_wide)

    print(f"\n[3/4] === ファンディング予測 OOS ===")
    print(f"    R²:      ML={r2_ml:.3f}  trailing={r2_tr:.3f}  {'ML勝ち✓' if r2_ml>r2_tr else 'ML負け'}")
    print(f"    rank-IC: ML={ic_ml:.3f}  trailing={ic_tr:.3f}  {'ML勝ち✓' if ic_ml>ic_tr else 'ML負け'}")

    # --- ブック比較: 予測加重 vs trailing加重 (+動的レバ) ------------------
    def book(weight_src, lev_mult=None):
        w = weight_src.clip(lower=0.0)
        w = w.div(w.sum(axis=1), axis=0).fillna(0.0)
        net = net_wide.fillna(0.0)
        if lev_mult is not None:
            net = net.mul(lev_mult, axis=0)
        return (w * net).sum(axis=1)

    # 動的レバ: 平均トレーリングボラが高い時に縮小（清算/ベーシス risk回避, 因果）
    rvol_avg = pd.DataFrame({c: feat_mat[c]["rvol9"] for c in coins}).mean(axis=1)
    target = rvol_avg.expanding(min_periods=50).median().shift(1)
    lev_mult = (target / rvol_avg.shift(1)).clip(0.5, 1.3).reindex(idx).fillna(1.0)

    res = {
        "trailing加重": _net_metrics(book(trail_wide).loc[pred_wide.dropna(how="all").index]),
        "予測加重(ML)": _net_metrics(book(pred_wide).loc[pred_wide.dropna(how="all").index]),
        "予測加重+動的レバ": _net_metrics(book(pred_wide, lev_mult).loc[pred_wide.dropna(how="all").index]),
    }
    print("[4/4] === ブック比較 (OOS期間, ネット) ===")
    print("    構成               | CAGR%  | Sharpe | maxDD%")
    print("    -------------------+--------+--------+--------")
    for name, m in res.items():
        print(f"    {name:<18} | {m['cagr']:6.2f} | {m['sharpe']:6.2f} | {m['maxdd']:6.2f}")
    print("    判定: 予測加重(ML) が trailing加重 を Sharpe/CAGR で上回れば、キャリー予測に価値あり。")
    return {"r2_ml": r2_ml, "r2_tr": r2_tr, "ic_ml": ic_ml, "ic_tr": ic_tr, "books": res}
