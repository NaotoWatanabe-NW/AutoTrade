"""spec_02 特徴量・ラベルの単体テスト。

受け入れ基準:
- triple-barrier が手計算と一致（上/下/時間切れ/両到達/未確定）
- ローリング正規化が未来を参照しない（因果的）
- ウィンドウ化テンソルの形状
- ラベル未確定の末尾サンプル除外
- 特徴量に絶対価格が含まれない
"""
import numpy as np
import pandas as pd
import pytest

from ml.features import indicators
from ml.features.feature_builder import build_features, _rolling_zscore
from ml.features.labeling import (
    triple_barrier_label,
    triple_barrier_outcome,
    label_distribution,
)
from ml.dataset import build_dataset, feature_names


UTC = "UTC"


def _ohlcv(closes, *, start="2024-01-01", freq, highs=None, lows=None, opens=None):
    idx = pd.date_range(start=start, periods=len(closes), freq=freq, tz=UTC)
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame(
        {
            "Open": pd.Series(opens, index=idx, dtype=float) if opens is not None else c,
            "High": pd.Series(highs, index=idx, dtype=float) if highs is not None else c,
            "Low": pd.Series(lows, index=idx, dtype=float) if lows is not None else c,
            "Close": c,
            "Volume": 0.0,
        }
    )


class TestTripleBarrier:
    def test_labels_upper_when_high_reaches_upper_first(self):
        # entry=100, atr=1, k=2 -> upper=102, lower=98。1本目で102到達
        high = np.array([102.0, 100.0])
        low = np.array([99.0, 99.0])
        assert triple_barrier_label(100.0, 1.0, high, low, k=2.0, horizon=2) == 1

    def test_labels_lower_when_low_reaches_lower_first(self):
        high = np.array([101.0, 101.0])
        low = np.array([97.0, 100.0])  # 1本目で98割れ
        assert triple_barrier_label(100.0, 1.0, high, low, k=2.0, horizon=2) == -1

    def test_labels_zero_on_timeout_within_horizon(self):
        high = np.array([100.5, 100.5, 100.5])
        low = np.array([99.5, 99.5, 99.5])  # どのバリアにも未到達
        assert triple_barrier_label(100.0, 1.0, high, low, k=2.0, horizon=3) == 0

    def test_labels_zero_when_both_barriers_touched_same_bar(self):
        high = np.array([103.0])  # upper到達
        low = np.array([97.0])    # 同一バーで lower も到達 → 判定不能
        assert triple_barrier_label(100.0, 1.0, high, low, k=2.0, horizon=1) == 0

    def test_undetermined_when_future_too_short_and_no_touch(self):
        high = np.array([100.5])  # 未到達かつ horizon 本に満たない
        low = np.array([99.5])
        assert triple_barrier_label(100.0, 1.0, high, low, k=2.0, horizon=3) is None

    def test_first_touch_wins_over_later_bar(self):
        # 1本目は未到達、2本目で upper 先到達
        high = np.array([100.5, 102.0, 97.0])
        low = np.array([99.5, 100.0, 97.0])
        assert triple_barrier_label(100.0, 1.0, high, low, k=2.0, horizon=3) == 1


class TestTripleBarrierOutcome:
    def test_upper_touch_returns_positive_barrier_return(self):
        high = np.array([102.0])
        low = np.array([100.0])
        close = np.array([102.0])
        label, ret = triple_barrier_outcome(100.0, 1.0, high, low, close, k=2.0, horizon=1)
        assert label == 1
        assert ret == pytest.approx(2.0 / 100.0)

    def test_lower_touch_returns_negative_barrier_return(self):
        high = np.array([100.0])
        low = np.array([98.0])
        close = np.array([98.0])
        label, ret = triple_barrier_outcome(100.0, 1.0, high, low, close, k=2.0, horizon=1)
        assert label == -1
        assert ret == pytest.approx(-2.0 / 100.0)

    def test_timeout_returns_close_to_close_return(self):
        high = np.array([100.5, 100.5])
        low = np.array([99.5, 99.5])
        close = np.array([100.5, 100.3])
        label, ret = triple_barrier_outcome(100.0, 1.0, high, low, close, k=2.0, horizon=2)
        assert label == 0
        assert ret == pytest.approx((100.3 - 100.0) / 100.0)

    def test_undetermined_when_future_too_short(self):
        high = np.array([100.5])
        low = np.array([99.5])
        close = np.array([100.5])
        assert triple_barrier_outcome(100.0, 1.0, high, low, close, k=2.0, horizon=3) is None


class TestRollingZscoreCausality:
    def test_zscore_uses_only_past_window(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        z = _rolling_zscore(s, window=3)

        # 先頭2つは履歴不足で NaN
        assert z.iloc[0] != z.iloc[0]  # NaN
        assert z.iloc[1] != z.iloc[1]
        # index2 は [1,2,3] の z-score。末尾値が将来に依存しないこと
        expected = (3.0 - 2.0) / pd.Series([1.0, 2.0, 3.0]).std()
        assert z.iloc[2] == pytest.approx(expected)

    def test_changing_future_values_does_not_change_past_zscore(self):
        base = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        altered = pd.Series([1.0, 2.0, 3.0, 99.0, 100.0])  # 未来だけ改変
        z_base = _rolling_zscore(base, window=3)
        z_alt = _rolling_zscore(altered, window=3)

        # index2 までは同一でなければならない（未来非参照）
        assert z_base.iloc[2] == pytest.approx(z_alt.iloc[2])

    def test_zero_variance_window_returns_zero(self):
        s = pd.Series([5.0, 5.0, 5.0, 5.0])
        z = _rolling_zscore(s, window=3)
        assert z.iloc[2] == 0.0


class TestFeatureBuilder:
    def setup_method(self):
        n = 300
        closes = list(100 + np.cumsum(np.random.default_rng(0).normal(0, 0.1, n)))
        self.df = _ohlcv(closes, freq="5min")
        self.feat = build_features(self.df, norm_window=50)

    def test_does_not_contain_absolute_price_columns(self):
        for col in ("Open", "High", "Low", "Close", "Volume"):
            assert col not in self.feat.columns

    def test_feature_values_are_bounded_or_normalized(self):
        # 絶対価格(~100)のような大きな値が紛れていないこと
        tail = self.feat.dropna()
        assert tail.abs().to_numpy().max() < 50.0

    def test_index_is_preserved(self):
        assert self.feat.index.equals(self.df.index)

    def test_includes_enriched_features(self):
        for col in ("mom_3", "mom_6", "mom_12", "rvol", "macd_hist",
                    "boll_bw", "rsi_slow", "body_ratio", "upper_wick", "lower_wick"):
            assert col in self.feat.columns

    def test_candle_ratios_are_bounded(self):
        tail = self.feat.dropna()
        assert tail["body_ratio"].abs().max() <= 1.0
        assert tail["upper_wick"].between(0.0, 1.0).all()
        assert tail["lower_wick"].between(0.0, 1.0).all()

    def test_enriched_feature_is_causal(self):
        # 末尾を改変しても過去行の macd_hist / mom は変わらない（未来非参照）
        df2 = self.df.copy()
        df2.iloc[-5:, df2.columns.get_loc("Close")] *= 1.5
        feat2 = build_features(df2, norm_window=50)
        mid = len(self.feat) - 20
        for col in ("macd_hist", "mom_6"):
            a, b = self.feat[col].iloc[mid], feat2[col].iloc[mid]
            assert a == pytest.approx(b, nan_ok=True)


class TestBuildDataset:
    # 上位足(H1)が十分な指標履歴を持てるよう、小さめの指標窓 + 十分な本数を使う
    FK = {"norm_window": 10, "atr_period": 5, "rsi_period": 5,
          "ma_fast": 5, "ma_slow": 10, "boll_window": 5}

    def _make_tf_data(self, n_m5=2000):
        rng = np.random.default_rng(42)
        m5_close = 100 + np.cumsum(rng.normal(0, 0.05, n_m5))
        m5 = _ohlcv(
            m5_close, freq="5min",
            highs=m5_close + 0.1, lows=m5_close - 0.1, opens=m5_close,
        )
        # M15/H1 は M5 をリサンプルして整合的に作る
        agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        m15 = m5.resample("15min").agg(agg).dropna()
        h1 = m5.resample("1h").agg(agg).dropna()
        return {"M5": m5, "M15": m15, "H1": h1}

    def setup_method(self):
        self.data = self._make_tf_data()
        self.window = {"M5": 20, "M15": 8, "H1": 4}
        self.X, self.y, self.meta = build_dataset(
            self.data, self.window, {"k": 1.5, "H": 12}, feature_kwargs=self.FK
        )

    def test_tensor_shapes_match_window_spec(self):
        n = len(self.y)
        assert n > 0
        n_feat = len(feature_names(self.FK))
        assert self.X["M5"].shape == (n, 20, n_feat)
        assert self.X["M15"].shape == (n, 8, n_feat)
        assert self.X["H1"].shape == (n, 4, n_feat)

    def test_no_nan_in_feature_tensors(self):
        for tf, arr in self.X.items():
            assert not np.isnan(arr).any(), f"{tf} に NaN"

    def test_labels_are_in_three_classes(self):
        assert set(np.unique(self.y)).issubset({-1, 0, 1})

    def test_meta_aligns_with_samples(self):
        assert len(self.meta) == len(self.y)
        assert (self.meta["label"].to_numpy() == self.y).all()
        assert (self.meta["upper"] > self.meta["entry_price"]).all()
        assert (self.meta["lower"] < self.meta["entry_price"]).all()

    def test_higher_tf_window_does_not_leak_future(self):
        # 各サンプルのアンカー時刻 t に対し、使った H1 バーの close はすべて t より前
        h1 = self.data["H1"]
        step = pd.Timedelta(hours=1)
        h1_close = h1.index + step
        for t in self.meta.index:
            used = h1_close[h1_close < t]
            assert len(used) >= self.window["H1"]  # 厳密 < で十分な本数が確保されている

    def test_label_distribution_sums_to_total(self):
        dist = label_distribution(self.y)
        assert dist[-1]["count"] + dist[0]["count"] + dist[1]["count"] == dist["total"]
        assert dist["total"] == len(self.y)

    def test_stride_subsamples_anchors_to_subset(self):
        # stride>1 はアンカーを間引く。サンプルは stride=1 の時刻の部分集合になる。
        Xs, ys, meta_s = build_dataset(
            self.data, self.window, {"k": 1.5, "H": 12},
            feature_kwargs=self.FK, stride=4,
        )
        assert 0 < len(ys) < len(self.y)
        assert set(meta_s.index).issubset(set(self.meta.index))
        # 採用アンカーは基準足上で 4 本間隔（= 20 分）に揃う
        gaps = meta_s.index.to_series().diff().dropna()
        assert (gaps % pd.Timedelta(minutes=20) == pd.Timedelta(0)).all()

    def test_stride_below_one_raises(self):
        with pytest.raises(ValueError):
            build_dataset(
                self.data, self.window, {"k": 1.5, "H": 12},
                feature_kwargs=self.FK, stride=0,
            )
