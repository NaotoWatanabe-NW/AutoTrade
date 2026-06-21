"""メタラベリング（二次ML take/skip 判定）の単体テスト。

- proposed_side / build_meta_features: 方向提案と特徴行列の構成
- build_meta_labels: net pnl>0 の二値ラベル（コスト込み）
- MetaLabeler: 学習可能性（黒字パターンに高い take 確率）・退化ケース
- simulate_with_side: take_score>=threshold のみ建玉し損益を積む
"""
import numpy as np
import pandas as pd
import pytest

from ml.meta_labeling import (
    BASE_META_FEATURES,
    MetaLabeler,
    build_meta_features,
    build_meta_labels,
    proposed_side,
    simulate_with_side,
)


def _proba(p_down, p_up):
    p_down = np.asarray(p_down, float)
    p_up = np.asarray(p_up, float)
    return np.column_stack([p_down, 1 - p_down - p_up, p_up])


def _meta(ret_longs):
    idx = pd.date_range("2024-01-01", periods=len(ret_longs), freq="5min", tz="UTC")
    return pd.DataFrame({"ret_long": ret_longs}, index=idx)


class TestSideAndFeatures:
    def test_side_is_up_when_p_up_exceeds_p_down(self):
        proba = _proba(p_down=[0.1, 0.6], p_up=[0.7, 0.2])
        assert list(proposed_side(proba)) == [1, -1]

    def test_features_include_base_columns_without_context(self):
        proba = _proba(p_down=[0.2], p_up=[0.6])
        X, side = build_meta_features(proba)
        assert X.shape == (1, len(BASE_META_FEATURES))
        # conf = |p_up - p_down| = 0.4, side = +1
        assert X[0, 3] == pytest.approx(0.4)
        assert X[0, 4] == 1.0 and side[0] == 1

    def test_context_columns_are_appended(self):
        proba = _proba(p_down=[0.2, 0.3], p_up=[0.6, 0.1])
        ctx = np.array([[1.0, 2.0], [3.0, 4.0]])
        X, _ = build_meta_features(proba, context=ctx)
        assert X.shape == (2, len(BASE_META_FEATURES) + 2)
        assert list(X[1, -2:]) == [3.0, 4.0]

    def test_context_length_mismatch_raises(self):
        proba = _proba(p_down=[0.2], p_up=[0.6])
        with pytest.raises(ValueError):
            build_meta_features(proba, context=np.zeros((2, 2)))


class TestMetaLabels:
    def test_label_one_when_side_trade_is_net_profitable(self):
        # side=+1, ret_long=+0.02, cost=0.001 → pnl=+0.019>0 → 1
        side = np.array([1])
        labels = build_meta_labels(side, _meta([0.02]), cost=0.001)
        assert labels[0] == 1

    def test_label_zero_when_move_below_cost(self):
        # 方向は合っているが利幅がコスト未満 → skip すべき → 0
        side = np.array([1])
        labels = build_meta_labels(side, _meta([0.0005]), cost=0.001)
        assert labels[0] == 0

    def test_label_zero_when_side_is_wrong(self):
        # side=+1 だが価格は下落(ret_long<0) → 損失 → 0
        side = np.array([1])
        labels = build_meta_labels(side, _meta([-0.01]), cost=0.0)
        assert labels[0] == 0


class TestMetaLabelerLearnability:
    def test_learns_to_assign_higher_take_proba_to_profitable_pattern(self):
        # 特徴 conf が高いほど黒字、というパターンを学習できるか
        rng = np.random.default_rng(0)
        n = 600
        conf = rng.uniform(0, 1, n)
        # conf>0.5 のとき take すべき(1)、それ以外 skip(0)（ノイズ少々）
        y = (conf + rng.normal(0, 0.05, n) > 0.5).astype(int)
        X = np.column_stack([1 - conf, np.zeros(n), conf, conf, np.ones(n)])
        clf = MetaLabeler(min_samples_leaf=20).fit(X, y)
        proba = clf.take_proba(X)
        # 高 conf 群の take 確率が低 conf 群より明確に高い
        assert proba[conf > 0.7].mean() > proba[conf < 0.3].mean() + 0.3

    def test_single_class_falls_back_to_constant(self):
        X = np.zeros((10, 5))
        clf = MetaLabeler().fit(X, np.ones(10, dtype=int))  # 全部 take=1
        assert np.allclose(clf.take_proba(X), 1.0)
        assert clf.feature_importances_ is None


class TestSimulateWithSide:
    def test_trades_only_above_take_threshold(self):
        side = np.array([1, -1, 1])
        take = np.array([0.9, 0.2, 0.8])  # 中央は閾値未満で見送り
        meta = _meta([0.02, 0.03, -0.01])
        out = simulate_with_side(side, take, meta, threshold=0.5, cost=0.0)
        assert len(out["trades"]) == 2
        # ロング(+0.02) と ロング(-0.01) → 最終エクイティ 1+0.02-0.01
        assert out["equity"].iloc[-1] == pytest.approx(1.0 + 0.02 - 0.01)

    def test_no_trade_returns_empty(self):
        side = np.array([1, -1])
        take = np.array([0.1, 0.2])
        out = simulate_with_side(side, take, _meta([0.02, 0.03]), threshold=0.5, cost=0.0)
        assert out["metrics"]["n_trades"] == 0
        assert out["equity"].empty
