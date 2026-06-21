"""_skill_metrics（方向予測力の評価）の単体テスト。

コスト・しきい値に依存しない方向的中率/AUC が、予測力の有無を正しく反映するか。
"""
import numpy as np

from ml.train_simulate import _skill_metrics


def _proba(p_down, p_up):
    """p_down/p_up を指定し、残りを class0 に割り当てた (N,3) を作る。"""
    p_down = np.asarray(p_down, dtype=float)
    p_up = np.asarray(p_up, dtype=float)
    return np.column_stack([p_down, 1 - p_down - p_up, p_up])


def test_perfect_predictor_scores_one():
    y = np.array([1, -1, 1, -1])
    # 上には p_up 高、下には p_down 高
    proba = _proba(p_down=[0.1, 0.8, 0.2, 0.7], p_up=[0.8, 0.1, 0.7, 0.2])
    m = _skill_metrics(proba, y)
    assert m["dir_acc"] == 1.0
    assert m["auc"] == 1.0


def test_inverted_predictor_scores_zero():
    y = np.array([1, -1, 1, -1])
    # わざと逆（上に p_down 高）にする → 的中率0・AUC0
    proba = _proba(p_down=[0.8, 0.1, 0.7, 0.2], p_up=[0.1, 0.8, 0.2, 0.7])
    m = _skill_metrics(proba, y)
    assert m["dir_acc"] == 0.0
    assert m["auc"] == 0.0


def test_flat_labels_are_ignored():
    # class0(=様子見) は方向評価から除外され、残りの ±1 のみで判定される
    y = np.array([0, 1, -1, 0])
    proba = _proba(p_down=[0.5, 0.1, 0.9, 0.5], p_up=[0.3, 0.9, 0.1, 0.3])
    m = _skill_metrics(proba, y)
    assert m["dir_acc"] == 1.0  # index1(up)/index2(down) を正しく当てる

def test_no_directional_truth_returns_nan():
    y = np.array([0, 0, 0])
    proba = _proba(p_down=[0.3, 0.3, 0.3], p_up=[0.4, 0.4, 0.4])
    m = _skill_metrics(proba, y)
    assert np.isnan(m["dir_acc"]) and np.isnan(m["auc"])


def test_single_direction_class_gives_acc_but_nan_auc():
    # 真ラベルが +1 のみ → 的中率は計算できるが AUC は未定義(NaN)
    y = np.array([1, 1, 1])
    proba = _proba(p_down=[0.1, 0.2, 0.1], p_up=[0.8, 0.7, 0.8])
    m = _skill_metrics(proba, y)
    assert m["dir_acc"] == 1.0
    assert np.isnan(m["auc"])
