"""確率較正（温度スケーリング）。

GRU の softmax は過信しがちで、確信度をそのまま EV 計算に使うと低確信トレードを
過大評価する。温度 T で確率を平滑化し、較正された確率を返す:
    p_cal = softmax(log(p) / T)
T>1 で確信度を下げ、T<1 で上げる。T は較正用データで NLL 最小化により求める。

logits を直接持たなくても、log(p) を擬似 logits に使えば softmax(log(p))=p なので
温度スケーリングが成立する（モデル改変不要）。
"""
import numpy as np

_EPS = 1e-12


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def apply_temperature(proba: np.ndarray, T: float) -> np.ndarray:
    """温度 T で較正した確率を返す。T=1 は恒等。"""
    logits = np.log(np.clip(proba, _EPS, 1.0))
    return _softmax(logits / T)


def nll(proba: np.ndarray, y: np.ndarray) -> float:
    """多クラス負の対数尤度（y は {-1,0,1}）。較正の良し悪しの指標。"""
    idx = (np.asarray(y) + 1).astype(int)
    p = np.clip(proba[np.arange(len(idx)), idx], _EPS, 1.0)
    return float(-np.mean(np.log(p)))


def fit_temperature(
    proba: np.ndarray,
    y: np.ndarray,
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> float:
    """較正用データで NLL を最小化する温度 T を返す。

    1次元の滑らかな最適化なので scipy の有界スカラー最小化を使う。
    """
    from scipy.optimize import minimize_scalar

    idx = (np.asarray(y) + 1).astype(int)
    logits = np.log(np.clip(proba, _EPS, 1.0))

    def objective(T: float) -> float:
        p = _softmax(logits / T)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(idx)), idx], _EPS, 1.0))))

    res = minimize_scalar(objective, bounds=bounds, method="bounded")
    return float(res.x)
