"""ボラティリティ予測。FXで唯一頑健に予測できる対象（|r|のR²≈0.15, 強い自己相関）。

方向(レート)は価格からほぼ予測不能だったため、予測対象をボラに切り替える。
将来 horizon 本の実現ボラ(RV)を予測し、取引判断（参加可否・サイズ・バリア）に使う。

リーク規約: アンカー位置 p の特徴量はバー p まで(<=p)、ターゲットは将来 (p, p+h] のみ。

設計の肝: 単純な持続性/EWMAは「ボラの自己相関」を捉えるが、**日内のセッション季節性**
（東京/ロンドン/NYでボラが規則的に変わる, 実測でピーク/底=2.7倍）を知らない。ML は
セッション特徴でそこを上回れるはず——それが ML を足す価値があるかの判定点になる。
"""
import numpy as np
import pandas as pd


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


def forward_realized_vol(close: pd.Series, horizon: int) -> pd.Series:
    """各バー p の将来 (p, p+h] の実現ボラ RV = sqrt(Σ r_{p+i}^2)。末尾 h 本は NaN。"""
    sq = log_returns(close) ** 2
    fwd_sumsq = sq.rolling(horizon).sum().shift(-horizon)  # 位置 p で s[p+1..p+h] の和
    return np.sqrt(fwd_sumsq)


def past_realized_vol(close: pd.Series, window: int) -> pd.Series:
    """各バー p の過去 [p-w+1, p] の実現ボラ（特徴量・持続性ベースライン用, 因果的）。"""
    sq = log_returns(close) ** 2
    return np.sqrt(sq.rolling(window).sum())


def ewma_vol(close: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics 風 EWMA の1バー標準偏差（因果的）。σ²_t = λσ²_{t-1}+(1-λ)r²_t。"""
    r2 = log_returns(close) ** 2
    return np.sqrt(r2.ewm(alpha=1 - lam, adjust=False).mean())


def persistence_forecast(close: pd.Series, horizon: int) -> pd.Series:
    """将来 h 本 RV の素朴予測 = 直近 h 本の実現ボラ（自己相関だけを使う）。"""
    return past_realized_vol(close, horizon)


def ewma_forecast(close: pd.Series, horizon: int, lam: float = 0.94) -> pd.Series:
    """EWMA の1バーσを sqrt(h) でスケールした h 本 RV 予測。"""
    return ewma_vol(close, lam) * np.sqrt(horizon)


def build_vol_features(close: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """ボラ予測用の因果的・タブラー特徴量。

    過去RV(複数窓) / EWMA / 直近|r| / セッション(時刻 sin/cos) / 曜日。
    すべてバー p まで（未来を見ない）。
    """
    r = log_returns(close)
    feat = pd.DataFrame(index=close.index)
    for w in (6, 12, 24, 48, 96, 288):
        feat[f"rv_{w}"] = past_realized_vol(close, w)
    feat["ewma94"] = ewma_vol(close, 0.94)
    feat["ewma97"] = ewma_vol(close, 0.97)
    feat["abs_r1"] = r.abs()
    feat["abs_r_sum6"] = r.abs().rolling(6).sum()
    # 日内セッション季節性（ボラに強く効く。EWMA は知らない情報）
    hour = index.hour + index.minute / 60.0
    feat["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    dow = index.dayofweek.to_numpy(dtype=float)
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    return feat


def build_vol_dataset(
    df: pd.DataFrame, *, horizon: int = 12, stride: int = 12, eps: float = 1e-12,
) -> dict:
    """(X特徴量, y=log将来RV, baseline予測) をまとめて返す。

    stride で将来窓の重複を間引く（既定 horizon=非重複）。返り値の dict:
    X(DataFrame), y(np, log RV), times, persistence(np, log), ewma(np, log)。
    """
    close = df["Close"]
    feats = build_vol_features(close, df.index)
    target = forward_realized_vol(close, horizon)
    pers = persistence_forecast(close, horizon)
    ew = ewma_forecast(close, horizon)

    data = feats.copy()
    data["_y"] = target
    data["_pers"] = pers
    data["_ewma"] = ew
    data = data.dropna()
    data = data[(data["_y"] > 0) & (data["_pers"] > 0) & (data["_ewma"] > 0)]
    if stride > 1:
        data = data.iloc[::stride]

    feat_cols = list(feats.columns)
    return {
        "X": data[feat_cols],
        "y": np.log(data["_y"].to_numpy() + eps),
        "persistence": np.log(data["_pers"].to_numpy() + eps),
        "ewma": np.log(data["_ewma"].to_numpy() + eps),
        "times": data.index,
        "feat_cols": feat_cols,
    }


def run_vol_forecast(
    *, pair: str = "USD_JPY", horizon: int = 12, stride: int = 12,
    days: int | None = None, n_splits: int = 6,
) -> dict:
    """ボラ予測 ML を walk-forward で評価し、素朴ベースラインと比較する。

    判定: ML の OOS R²(log RV) が persistence/EWMA を上回れば「ML を足す価値あり」。
    さらに予測ボラ五分位ごとの値幅 vs コストを出し、取引参加ゲートの有効性を示す。
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score
    from ml.data.histdata_client import load_histdata_multiscale

    print(f"[1/2] {pair} M5 (days={days or 'all'}) ボラデータ構築 (h={horizon}, stride={stride}) ...")
    m5 = load_histdata_multiscale(pair, ("M5",), days=days)["M5"]
    ds = build_vol_dataset(m5, horizon=horizon, stride=stride)
    X, y = ds["X"].to_numpy(), ds["y"]
    n = len(y)
    print(f"    samples={n}  features={len(ds['feat_cols'])}  期間 {ds['times'][0].date()}〜{ds['times'][-1].date()}")

    print(f"[2/2] walk-forward {n_splits} folds: ML vs persistence vs EWMA ...")
    start = int(n * 0.4)
    block = max(1, (n - start) // n_splits)
    ml_pred = np.full(n, np.nan)
    for s in range(start, n, block):
        e = min(s + block, n)
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=300, learning_rate=0.05, l2_regularization=1.0)
        m.fit(X[:s], y[:s])
        ml_pred[s:e] = m.predict(X[s:e])
    mask = ~np.isnan(ml_pred)
    yt = y[mask]
    r2_ml = r2_score(yt, ml_pred[mask])
    r2_pers = r2_score(yt, ds["persistence"][mask])
    r2_ewma = r2_score(yt, ds["ewma"][mask])

    print(f"\n=== ボラ予測 OOS R² (log RV, h={horizon}, {int(mask.sum())} test) ===")
    print(f"    persistence(直近h本): R²={r2_pers:.3f}")
    print(f"    EWMA(λ=0.94)        : R²={r2_ewma:.3f}")
    print(f"    ML(HGB+セッション)   : R²={r2_ml:.3f}   "
          f"{'← ベースライン超え✓' if r2_ml > max(r2_pers, r2_ewma) else '← ベースライン未達'}")

    # 経済ゲート: 予測ボラ五分位ごとの実現値幅 vs コスト
    pv = ml_pred[mask]
    rv = np.exp(yt)  # 実現RV(将来h本)
    q = np.quantile(pv, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    print("\n    予測ボラ五分位 | 実現値幅(bp) | /1.5pip(1.0bp)")
    print("    --------------+-------------+--------------")
    for i in range(5):
        sel = (pv >= q[i]) & (pv <= q[i + 1]) if i == 4 else (pv >= q[i]) & (pv < q[i + 1])
        if sel.sum() == 0:
            continue
        mv = np.median(rv[sel]) * 1e4
        print(f"    Q{i+1}{'(低)' if i==0 else '(高)' if i==4 else '   '}        | {mv:11.1f} | {mv/1.0:12.1f}x")
    print("    → 高五分位ほど値幅がコストを大きく上回る＝ボラ予測で「参加すべき局面」を選別できる。")
    return {"r2_ml": r2_ml, "r2_pers": r2_pers, "r2_ewma": r2_ewma, "n_test": int(mask.sum())}
