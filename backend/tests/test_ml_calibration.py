"""確率較正（温度スケーリング）の単体テスト。"""
import numpy as np

from ml.calibration import apply_temperature, fit_temperature, nll


def _proba(rows):
    return np.array(rows, dtype=float)


def test_temperature_one_is_identity():
    p = _proba([[0.2, 0.3, 0.5], [0.6, 0.1, 0.3]])
    assert np.allclose(apply_temperature(p, 1.0), p, atol=1e-9)


def test_high_temperature_reduces_confidence():
    # T>1 は確率を一様(1/3)へ寄せる＝最大確率が下がる
    p = _proba([[0.05, 0.05, 0.90]])
    cal = apply_temperature(p, 3.0)
    assert cal.max() < 0.90
    assert np.allclose(cal.sum(), 1.0)


def test_low_temperature_sharpens_confidence():
    p = _proba([[0.2, 0.3, 0.5]])
    cal = apply_temperature(p, 0.5)
    assert cal.max() > 0.5  # よりとがる


def test_fit_temperature_calibrates_overconfident_model():
    # 真は五分五分なのに 0.9/0.1 と自信過剰 → T>1 が選ばれ NLL が改善する
    rng = np.random.default_rng(0)
    n = 2000
    y = rng.integers(0, 2, n) * 2 - 1  # {-1, +1}
    proba = np.zeros((n, 3))
    # 予測は当たっていないのに高確信（up/down を五分でランダムに割当）
    pred_up = rng.integers(0, 2, n).astype(bool)
    proba[pred_up] = [0.05, 0.05, 0.90]
    proba[~pred_up] = [0.90, 0.05, 0.05]

    T = fit_temperature(proba, y)
    assert T > 1.0  # 自信過剰を矯正する方向
    assert nll(apply_temperature(proba, T), y) < nll(proba, y)


def test_fit_temperature_leaves_calibrated_model_near_one():
    # 確信度どおりの的中率を持つデータでは T≈1 付近
    rng = np.random.default_rng(1)
    n = 4000
    proba = np.tile([0.25, 0.05, 0.70], (n, 1))
    # +1 を 70%、-1 を 25%、0 を 5% で発生させる（確率と整合）
    u = rng.random(n)
    y = np.where(u < 0.70, 1, np.where(u < 0.95, -1, 0))
    T = fit_temperature(proba, y)
    assert 0.6 < T < 1.6
