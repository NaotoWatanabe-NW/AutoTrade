"""ボラティリティ予測の中核（実現ボラ・特徴量・データセット）の単体テスト。

最重要はリーク防止: forward_realized_vol は未来のみ、past/特徴量は過去のみを使うこと。
"""
import numpy as np
import pandas as pd
import pytest

from ml.volatility import (
    build_vol_dataset,
    build_vol_features,
    ewma_vol,
    forward_realized_vol,
    past_realized_vol,
)


def _series(closes):
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="5min", tz="UTC")
    return pd.Series(closes, index=idx, dtype=float)


def _ohlcv(closes):
    s = _series(closes)
    return pd.DataFrame({"Open": s, "High": s, "Low": s, "Close": s, "Volume": 0.0})


class TestForwardRealizedVol:
    def test_uses_only_future_returns(self):
        # 単一インパルス: バー3→4 で価格が動く(他は一定)。
        close = _series([100, 100, 100, 100, 101, 101, 101, 101])
        rv = forward_realized_vol(close, horizon=2)
        r = np.log(101 / 100)
        # アンカー2: 将来(3,4]の r は [r3=0, r4=ln(101/100)] → RV=|r|
        assert rv.iloc[2] == pytest.approx(abs(r))
        # アンカー4以降: 将来に動き無し → RV=0
        assert rv.iloc[5] == pytest.approx(0.0)

    def test_matches_manual_sum_of_squares(self):
        close = _series([100, 101, 102, 101, 103, 104])
        r = np.log(close / close.shift(1))
        h = 3
        rv = forward_realized_vol(close, h)
        # アンカー1: 将来(2,3,4) = r2,r3,r4
        expected = np.sqrt((r.iloc[2] ** 2 + r.iloc[3] ** 2 + r.iloc[4] ** 2))
        assert rv.iloc[1] == pytest.approx(expected)

    def test_last_horizon_bars_are_nan(self):
        close = _series([100, 101, 102, 103, 104])
        rv = forward_realized_vol(close, horizon=2)
        assert np.isnan(rv.iloc[-1]) and np.isnan(rv.iloc[-2])


class TestPastRealizedVolCausality:
    def test_uses_only_past_returns(self):
        # バー4→ のリターンは過去ボラに影響しない
        close = _series([100, 100, 100, 100, 100, 105, 105])
        pv = past_realized_vol(close, window=3)
        # アンカー4: 過去[2,3,4] のリターンは全部0 → 0
        assert pv.iloc[4] == pytest.approx(0.0)
        # アンカー5: 過去[3,4,5] に 100→105 の動きが入る → >0
        assert pv.iloc[5] > 0


class TestEwmaVol:
    def test_is_positive_and_causal_length(self):
        close = _series([100, 101, 100, 102, 101, 103])
        ev = ewma_vol(close, lam=0.94)
        assert (ev.dropna() >= 0).all()
        assert len(ev) == len(close)


class TestBuildVolDataset:
    def _make(self, n=4000, seed=0):
        rng = np.random.default_rng(seed)
        # ボラ・クラスタリングを持つ系列（GARCH風）
        vol = np.zeros(n)
        vol[0] = 0.001
        for i in range(1, n):
            vol[i] = np.sqrt(0.9 * vol[i - 1] ** 2 + 0.1 * (0.001 ** 2) + 0.05 * rng.normal() ** 2 * 1e-7)
        ret = rng.normal(0, 1, n) * vol
        close = 100 * np.exp(np.cumsum(ret))
        return _ohlcv(close)

    def setup_method(self):
        self.ds = build_vol_dataset(self._make(), horizon=12, stride=12)

    def test_no_nan_and_consistent_lengths(self):
        assert not self.ds["X"].isna().any().any()
        n = len(self.ds["y"])
        assert n > 0
        assert len(self.ds["persistence"]) == n == len(self.ds["ewma"]) == len(self.ds["times"])

    def test_target_is_log_of_positive_vol(self):
        # log RV なので有限値（exp して正）
        assert np.isfinite(self.ds["y"]).all()
        assert (np.exp(self.ds["y"]) > 0).all()

    def test_stride_thins_overlapping_windows(self):
        dense = build_vol_dataset(self._make(), horizon=12, stride=1)
        assert len(self.ds["y"]) < len(dense["y"])

    def test_features_include_session_terms(self):
        for col in ("hour_sin", "hour_cos", "rv_12", "ewma94"):
            assert col in self.ds["feat_cols"]
