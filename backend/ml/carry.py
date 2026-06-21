"""デルタ中立キャリー（ファンディング収穫）バックテスト ＋ リスク管理ゲート。

方向を予測しない構造的エッジ: 現物ロング＋無期限ショートで価格中立にし、
無期限のファンディング（平常時プラスに偏る）を 8h 毎に収穫する。

P&L 分解（単位ノーショナルあたり, 8h ステップ）:
  net = funding + (spot_ret - perp_ret)
      = ファンディング収穫 + ベーシス変動（デルタ中立なので小）

ML/リスク管理の役割: ファンディングがマイナスに転じるレジーム（弱気・SOL型）や
高ボラ局面でエクスポージャを落とす「ゲート」。因果的（過去情報のみ）に判定する。
"""
import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 3 * 365  # 8h × 3/日 × 365


def carry_pnl(df: pd.DataFrame) -> pd.DataFrame:
    """spot/perp/funding（8hグリッド）から単位ノーショナルの P&L 内訳を返す。"""
    spot_ret = df["spot"].pct_change()
    perp_ret = df["perp"].pct_change()
    basis = (spot_ret - perp_ret).fillna(0.0)   # long spot − short perp
    funding = df["funding"].fillna(0.0)          # ショートが受け取る（正のとき）
    return pd.DataFrame({"basis": basis, "funding": funding, "net": basis + funding},
                        index=df.index)


def funding_gate(funding: pd.Series, lookback: int = 9) -> pd.Series:
    """直近 lookback ステップ(=3日)の平均ファンディングが正なら参加(1)、さもなくば撤退(0)。

    shift(1) で「過去のみ」から決定（リーク防止）。
    """
    exp = (funding.rolling(lookback).mean().shift(1) > 0).astype(float)
    return exp.fillna(0.0)


def vol_gate(perp: pd.Series, lookback: int = 30, quantile: float = 0.9) -> pd.Series:
    """直近ボラが過去分布の上位 quantile を超える局面はエクスポージャ半減（清算/ベーシス risk回避）。"""
    ret = perp.pct_change()
    rvol = ret.rolling(lookback).std()
    thr = rvol.expanding(min_periods=lookback).quantile(quantile).shift(1)
    high = (rvol.shift(1) > thr)
    return pd.Series(np.where(high, 0.5, 1.0), index=perp.index).fillna(1.0)


def backtest(df: pd.DataFrame, *, exposure: pd.Series | None = None) -> dict:
    """キャリー戦略のnet損益指標を返す。exposure(0〜1) でエクスポージャを調整可能。

    年率は粗(funding+basis)。往復コスト≈0.3%は一度きりで保有年数に償却され僅少のため別掲。
    """
    pnl = carry_pnl(df)
    net = pnl["net"]
    if exposure is not None:
        net = net * exposure.reindex(net.index).fillna(0.0)
    equity = net.cumsum()
    ann = float(net.mean() * PERIODS_PER_YEAR * 100)
    sharpe = float(net.mean() / net.std() * np.sqrt(PERIODS_PER_YEAR)) if net.std() > 0 else 0.0
    dd = equity - equity.cummax()
    maxdd = float(dd.min() * 100)
    in_mkt = float((exposure > 0).mean() * 100) if exposure is not None else 100.0
    return {
        "ann_gross_pct": ann, "sharpe": sharpe, "maxdd_pct": maxdd,
        "pos_pct": float((net > 0).mean() * 100), "in_market_pct": in_mkt,
        "equity": equity, "net": net,
    }


def load_carry_data(symbol: str, days: int = 1460) -> pd.DataFrame:
    """現物8h・無期限8h・ファンディングを取得し 8h グリッドで整列して返す。"""
    from datetime import datetime, timezone, timedelta
    from ml.data.binance_client import (
        fetch_klines, fetch_funding, SPOT_URL, FUTURES_URL,
    )

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    spot = fetch_klines(symbol, "H8", start, end, base_url=SPOT_URL)["Close"]
    perp = fetch_klines(symbol, "H8", start, end, base_url=FUTURES_URL)["Close"]
    funding = fetch_funding(symbol, start, end)

    perp_df = fetch_klines(symbol, "H8", start, end, base_url=FUTURES_URL)
    idx = perp.index
    return pd.DataFrame({
        "spot": spot.reindex(idx, method="ffill"),
        "perp": perp,
        "perp_high": perp_df["High"],
        "funding": funding.reindex(idx, method="ffill"),
    }).dropna()


def backtest_realistic(
    df: pd.DataFrame, *, leverage: float = 3.0, fee_spot: float = 0.001,
    fee_perp: float = 0.0005, maint: float = 0.005, exposure: pd.Series | None = None,
) -> dict:
    """レバレッジ・手数料・清算・ゲート転換コストを織り込んだ net 損益。

    - 有効エクスポージャ e = L/(L+1)（現物N + 先物証拠金N/L を拘束 → 資本効率）。
    - 転換コスト: ゲートで建玉/手仕舞いするたび (fee_spot+fee_perp)×|Δexposure|×e。
    - 清算: 8h 足の intra-bar 逆行(perp高値) が 1/L−maint を超えたら計上。デルタ中立は
      現物ゲインが緩衝するため損失は限定的だが、再構築の往復コストを課す。
    """
    pnl = carry_pnl(df)
    e = leverage / (leverage + 1.0)
    fee = fee_spot + fee_perp
    if exposure is None:
        exposure = pd.Series(1.0, index=df.index)
    exp = exposure.reindex(df.index).fillna(0.0).clip(0.0, 1.0).to_numpy()
    fund = pnl["funding"].to_numpy()
    basis = pnl["basis"].to_numpy()
    adverse = (df["perp_high"] / df["perp"].shift(1) - 1.0).fillna(0.0).to_numpy()
    liq_thr = 1.0 / leverage - maint

    net = np.empty(len(exp))
    prev_e = 0.0
    n_liq = 0
    for i in range(len(exp)):
        ex = exp[i]
        gross = e * ex * (fund[i] + basis[i])
        trans = e * abs(ex - prev_e) * fee
        liq = 0.0
        if ex > 0 and leverage > 1 and adverse[i] >= liq_thr:
            n_liq += 1
            liq = e * fee  # 再構築の往復コスト（ヘッジ緩衝のため証拠金全損ではない）
        net[i] = gross - trans - liq
        prev_e = ex

    net = pd.Series(net, index=df.index)
    equity = (1.0 + net).cumprod()
    yrs = len(net) / PERIODS_PER_YEAR
    cagr = float((equity.iloc[-1] ** (1 / yrs) - 1) * 100) if yrs > 0 and equity.iloc[-1] > 0 else float("nan")
    sharpe = float(net.mean() / net.std() * np.sqrt(PERIODS_PER_YEAR)) if net.std() > 0 else 0.0
    dd = float((equity / equity.cummax() - 1.0).min() * 100)
    return {"cagr_pct": cagr, "sharpe": sharpe, "maxdd_pct": dd,
            "in_market_pct": float((exp > 0).mean() * 100), "n_liq": n_liq,
            "net": net, "equity": equity}


def gated_net(df: pd.DataFrame, *, leverage: float, gate_lookback: int = 9,
              fee_spot: float = 0.001, fee_perp: float = 0.0005) -> pd.Series:
    """ファンディング・ゲート付きの現実的 net リターン系列（ポートフォリオ用）。"""
    exp = funding_gate(df["funding"], gate_lookback)
    return backtest_realistic(df, leverage=leverage, exposure=exp,
                              fee_spot=fee_spot, fee_perp=fee_perp)["net"]


def run_carry_realistic(
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT"),
    days: int = 1460, leverages: tuple[float, ...] = (2.0, 3.0, 5.0),
) -> dict:
    """現実的コスト/レバ/清算込みで、無ゲート vs ファンディングゲートを比較（レバ別）。"""
    print(f"=== 現実的キャリー (days={days}, 手数料 現物0.10%/先物0.05%, 清算考慮) ===")
    print("    symbol | レバ | 方式        | CAGR%  | Sharpe | maxDD% | 在場% | 清算回数")
    print("    -------+------+-------------+--------+--------+--------+-------+--------")
    out = {}
    for sym in symbols:
        try:
            df = load_carry_data(sym, days)
        except Exception as e:
            print(f"    {sym}: skip ({str(e)[:40]})")
            continue
        out[sym] = {}
        for L in leverages:
            always = backtest_realistic(df, leverage=L)
            gated = backtest_realistic(df, leverage=L, exposure=funding_gate(df["funding"]))
            out[sym][L] = {"always": always, "gated": gated}
            for name, r in [("常時", always), ("ゲート", gated)]:
                print(f"    {sym.replace('USDT',''):<6} | {L:>3.0f}x | {name:<11} | "
                      f"{r['cagr_pct']:6.2f} | {r['sharpe']:6.2f} | {r['maxdd_pct']:6.2f} | "
                      f"{r['in_market_pct']:4.0f}% | {r['n_liq']:>4}")
        print("    -------+------+-------------+--------+--------+--------+-------+--------")
    return out


def run_carry_portfolio(
    symbols: tuple[str, ...] = (
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
        "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    ),
    days: int = 1460, leverage: float = 3.0,
) -> dict:
    """多コインのキャリーブック: 各コイン 1/N、ファンディング・ゲートで負レジームは cash。

    在場コインで等加重した分散ポートフォリオを単一コインと比較する。
    """
    print(f"=== 多コイン・キャリーブック ({len(symbols)}銘柄, レバ{leverage:.0f}x, ゲート選択) ===")
    nets = {}
    for sym in symbols:
        try:
            df = load_carry_data(sym, days)
            if len(df) < 100:
                continue
            nets[sym] = gated_net(df, leverage=leverage)
        except Exception as e:
            print(f"    {sym}: skip ({str(e)[:40]})")
    if not nets:
        print("    データ取得失敗"); return {}

    mat = pd.DataFrame(nets)                     # 行=8h, 列=コイン（上場前はNaN）
    port = mat.mean(axis=1, skipna=True).fillna(0.0)  # 在場コイン等加重
    n_active = mat.notna().sum(axis=1)

    print(f"    取得 {len(nets)} 銘柄  期間 {mat.index.min().date()}〜{mat.index.max().date()}")
    print("    銘柄    | CAGR%  | Sharpe | maxDD%")
    print("    --------+--------+--------+--------")
    for sym in nets:
        m = _net_metrics(nets[sym].fillna(0.0))
        print(f"    {sym.replace('USDT',''):<7} | {m['cagr']:6.2f} | {m['sharpe']:6.2f} | {m['maxdd']:6.2f}")
    pm = _net_metrics(port)
    print("    --------+--------+--------+--------")
    print(f"    PORT    | {pm['cagr']:6.2f} | {pm['sharpe']:6.2f} | {pm['maxdd']:6.2f}  "
          f"(平均在場 {n_active.mean():.1f}/{len(nets)}銘柄)")
    print("    判定: ポートフォリオの Sharpe が単一コインを上回れば、分散＋ゲート選択で頑健性向上。")
    return {"per_coin": nets, "portfolio": port, "metrics": pm}


def run_carry_portfolio_weighted(
    symbols: tuple[str, ...] = (
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
        "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT",
    ),
    days: int = 1460, leverage: float = 3.0, lookback: int = 9,
) -> dict:
    """キャリー加重ブック: 各コインを「直近の正ファンディング」に比例配分（負は0）。

    常時保有(churnしない)の各コイン net を、因果的な carry 強度で動的加重する。
    負キャリーのコインは自動的に除外され、BTC/ETH 等の良コインに集中する。
    """
    print(f"=== キャリー加重ブック ({len(symbols)}銘柄, レバ{leverage:.0f}x, 正ファンディング比例) ===")
    nets, weights = {}, {}
    for sym in symbols:
        try:
            df = load_carry_data(sym, days)
            if len(df) < 100:
                continue
            nets[sym] = backtest_realistic(df, leverage=leverage)["net"]  # 常時保有(churnなし)
            weights[sym] = df["funding"].rolling(lookback).mean().shift(1).clip(lower=0.0)
        except Exception as e:
            print(f"    {sym}: skip ({str(e)[:40]})")
    if not nets:
        print("    データ取得失敗"); return {}

    net_mat = pd.DataFrame(nets)
    w_mat = pd.DataFrame(weights).reindex(net_mat.index)
    w_mat = w_mat.where(net_mat.notna())          # データのある所だけ
    w_norm = w_mat.div(w_mat.sum(axis=1), axis=0)  # 行で正規化（合計1, 全0ならNaN=cash）
    port = (w_norm.fillna(0.0) * net_mat.fillna(0.0)).sum(axis=1)

    deployed = w_mat.gt(0).sum(axis=1)
    pm = _net_metrics(port)
    print(f"    取得 {len(nets)} 銘柄  期間 {net_mat.index.min().date()}〜{net_mat.index.max().date()}")
    print(f"    キャリー加重 PORT | CAGR {pm['cagr']:.2f}% | Sharpe {pm['sharpe']:.2f} | "
          f"maxDD {pm['maxdd']:.2f}%  (平均保有 {deployed.mean():.1f}銘柄)")
    print("    比較: 等加重PORT・単一BTC を上回れば、carry加重選択が正解。")
    return {"portfolio": port, "metrics": pm}


def _net_metrics(net: pd.Series) -> dict:
    eq = (1.0 + net).cumprod()
    yrs = len(net) / PERIODS_PER_YEAR
    cagr = (eq.iloc[-1] ** (1 / yrs) - 1) * 100 if yrs > 0 and eq.iloc[-1] > 0 else float("nan")
    sharpe = net.mean() / net.std() * np.sqrt(PERIODS_PER_YEAR) if net.std() > 0 else 0.0
    maxdd = (eq / eq.cummax() - 1.0).min() * 100
    return {"cagr": float(cagr), "sharpe": float(sharpe), "maxdd": float(maxdd)}


def run_carry(symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT"),
              days: int = 1460) -> dict:
    """常時保有 vs ファンディング・ゲート vs ＋ボラ・ゲート を比較する。"""
    print(f"=== デルタ中立キャリー バックテスト (days={days}, 単位ノーショナル) ===")
    print("    symbol | 方式            | 年率%  | Sharpe | maxDD% | 在場% | 正期間%")
    print("    -------+-----------------+--------+--------+--------+-------+--------")
    out = {}
    for sym in symbols:
        df = load_carry_data(sym, days)
        always = backtest(df)
        fg = funding_gate(df["funding"])
        gated = backtest(df, exposure=fg)
        vg = (fg * vol_gate(df["perp"])).clip(0, 1)
        gated_v = backtest(df, exposure=vg)
        out[sym] = {"always": always, "funding_gate": gated, "both_gate": gated_v}
        for name, r in [("常時保有", always), ("ファンディングゲート", gated), ("＋ボラゲート", gated_v)]:
            print(f"    {sym.replace('USDT',''):<6} | {name:<13} | {r['ann_gross_pct']:6.2f} | "
                  f"{r['sharpe']:6.2f} | {r['maxdd_pct']:6.2f} | {r['in_market_pct']:4.0f}% | {r['pos_pct']:5.1f}")
        print("    -------+-----------------+--------+--------+--------+-------+--------")
    print("    年率=粗(funding+basis)。別途 往復コスト≈0.3%(一度) + 微小なリバランス。")
    print("    判定: BTC/ETH常時保有でSharpeとmaxDDが許容範囲ならキャリーに勝算。"
          "ゲートが弱気/負ファンディング期(SOL等)のmaxDDを改善するか。")
    return out
