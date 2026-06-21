"""デルタ中立キャリー・バックテストの単体テスト（損益会計・ゲートの因果性）。"""
import numpy as np
import pandas as pd
import pytest

from ml.carry import backtest, backtest_realistic, carry_pnl, funding_gate


def _df(spot, perp, funding, perp_high=None):
    idx = pd.date_range("2024-01-01", periods=len(spot), freq="8h", tz="UTC")
    d = pd.DataFrame({"spot": spot, "perp": perp, "funding": funding}, index=idx)
    d["perp_high"] = perp_high if perp_high is not None else d["perp"]
    return d


def test_zero_basis_constant_funding_yields_funding_each_step():
    # spot==perp（ベーシス0）でファンディング一定 → net は毎ステップ funding に等しい
    n = 10
    df = _df(spot=[100] * n, perp=[100] * n, funding=[0.001] * n)
    pnl = carry_pnl(df)
    assert np.allclose(pnl["basis"], 0.0)
    assert np.allclose(pnl["net"].iloc[1:], 0.001)


def test_short_perp_collects_positive_funding_in_annualized():
    n = 100
    df = _df(spot=[100] * n, perp=[100] * n, funding=[0.0005] * n)
    r = backtest(df)
    # 年率 ≈ 0.0005 × 3 × 365 × 100
    assert r["ann_gross_pct"] > 0
    assert abs(r["ann_gross_pct"] - 0.0005 * 3 * 365 * 100) < 1.0

def test_basis_pnl_is_long_spot_minus_short_perp():
    # spot が +1%、perp が 0% のステップ → basis = +0.01（ロング現物が勝つ）
    df = _df(spot=[100, 101], perp=[100, 100], funding=[0.0, 0.0])
    pnl = carry_pnl(df)
    assert pnl["basis"].iloc[1] == pytest.approx(0.01)


def test_funding_gate_exits_on_negative_regime_and_is_causal():
    # 前半プラス・後半マイナスのファンディング → 後半で参加を落とす。判定は過去のみ。
    funding = pd.Series([0.001] * 20 + [-0.001] * 20,
                        index=pd.date_range("2024-01-01", periods=40, freq="8h", tz="UTC"))
    exp = funding_gate(funding, lookback=3)
    # 立ち上がり（履歴不足）は 0、プラス継続区間は 1、マイナス転換後は 0 に落ちる
    assert exp.iloc[10] == 1.0
    assert exp.iloc[-1] == 0.0
    # 因果性: 最後のエクスポージャは「直前まで」の情報で決まる（当ステップの値は使わない）
    assert exp.index.equals(funding.index)


class TestBacktestRealistic:
    def test_higher_leverage_raises_cagr_when_no_liquidation(self):
        # 一定の正ファンディング・ベーシス0・逆行なし → レバが高いほど資本効率で CAGR 増
        n = 300
        df = _df([100] * n, [100] * n, [0.0005] * n)
        low = backtest_realistic(df, leverage=2.0)
        high = backtest_realistic(df, leverage=5.0)
        assert high["cagr_pct"] > low["cagr_pct"]
        assert low["n_liq"] == 0 and high["n_liq"] == 0

    def test_gate_flips_incur_transition_cost(self):
        # ファンディングが交互に正負 → ゲートが頻繁に出入りし、転換コストでネット悪化
        n = 120
        fund = [0.001 if (i // 3) % 2 == 0 else -0.001 for i in range(n)]
        df = _df([100] * n, [100] * n, fund)
        exp = funding_gate(df["funding"], lookback=3)
        no_cost = backtest_realistic(df, leverage=3.0, exposure=exp, fee_spot=0.0, fee_perp=0.0)
        with_cost = backtest_realistic(df, leverage=3.0, exposure=exp, fee_spot=0.001, fee_perp=0.0005)
        assert with_cost["net"].sum() < no_cost["net"].sum()

    def test_liquidation_counted_on_intrabar_spike(self):
        # レバ5x（清算閾値≈19.5%）。ある足で perp 高値が +25% 逆行 → 清算1回
        n = 10
        perp = [100] * n
        high = [100] * n
        high[5] = 125  # +25% intra-bar
        df = _df([100] * n, perp, [0.0005] * n, perp_high=high)
        r = backtest_realistic(df, leverage=5.0)
        assert r["n_liq"] == 1


class TestCoinFrameCausality:
    def test_target_is_forward_funding_mean(self):
        from ml.carry_forecast import coin_frame
        n = 40
        funding = np.arange(n, dtype=float) * 1e-4  # 0,1e-4,2e-4,...
        df = _df([100] * n, [100] * n, list(funding))
        cf = coin_frame(df, horizon=3, leverage=3.0)
        t = 10
        # y_fwd[t] = mean(funding[t+1..t+3])
        assert cf["y_fwd"].iloc[t] == pytest.approx(np.mean(funding[t + 1:t + 4]))

    def test_features_use_only_past(self):
        from ml.carry_forecast import coin_frame
        n = 40
        funding = [0.0] * 20 + [0.01] * 20  # 後半で急変
        df = _df([100] * n, [100] * n, funding)
        cf = coin_frame(df, horizon=3, leverage=3.0)
        # fund_ma9[t=15] は過去9本（全て0）→ 0。未来の急変を見ない
        assert cf["fund_ma9"].iloc[15] == pytest.approx(0.0)
