"""メタラベリング: 取引する/しないの判断を二次MLで学習する (López de Prado 系)。

一次モデル(GRU)が方向 side を提案し、二次モデル(RandomForest)が
「そのトレードを取るべきか(take=1/skip=0)」を学習する。固定しきい値ルールの代替。

- side: p_up >= p_down なら +1、さもなくば -1（常に方向を提案）。
- メタ特徴: 一次の確率ベクトル + 確信度 + side + 決定時点の市場特徴(context)。
- メタラベル: その side で建てたとき net 黒字(pnl>0)だったか。コスト込みで「取るべき取引」を直接学習。

リーク防止: 一次モデルは別期間で学習し、メタ学習用ラベルは一次の OOS 予測から作ること
（同一期間で作ると一次が過学習してメタラベル分布が非現実的になる）。
"""
import numpy as np
import pandas as pd

from simulator.metrics import calc_metrics

# context を除いた基本メタ特徴の列名
BASE_META_FEATURES = ["p_down", "p_flat", "p_up", "conf", "side"]


def proposed_side(proba: np.ndarray) -> np.ndarray:
    """一次確率から方向を提案する。p_up >= p_down で +1、さもなくば -1。"""
    return np.where(proba[:, 2] >= proba[:, 0], 1, -1).astype(int)


def build_meta_features(
    proba: np.ndarray,
    *,
    context: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """一次確率(+任意の市場特徴 context)から二次モデル用の特徴行列と side を返す。

    context: (N, F) 決定時点の市場特徴（例: M5 最終足の特徴量）。None 可。
    """
    p_down, p_flat, p_up = proba[:, 0], proba[:, 1], proba[:, 2]
    side = proposed_side(proba)
    conf = np.abs(p_up - p_down)
    base = np.column_stack([p_down, p_flat, p_up, conf, side.astype(float)])
    if context is None:
        return base, side
    context = np.asarray(context, dtype=float)
    if len(context) != len(proba):
        raise ValueError("context と proba の長さが一致しません")
    return np.column_stack([base, context]), side


def build_meta_labels(side: np.ndarray, meta: pd.DataFrame, cost: float) -> np.ndarray:
    """提案 side で建てたときの net pnl>0 を 1、それ以外を 0 とする二値ラベル。"""
    ret_long = meta["ret_long"].to_numpy(dtype=float)
    pnl = side * ret_long - cost
    return (pnl > 0).astype(int)


class MetaLabeler:
    """take/skip を学習する二次分類器（RandomForest ラッパー）。

    浅い木 + 大きめの葉サイズで過学習を抑える。take_proba(X) で P(take) を返す。
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 5,
        min_samples_leaf: int = 50,
        random_state: int = 42,
    ):
        from sklearn.ensemble import RandomForestClassifier

        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        self._single_class: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MetaLabeler":
        y = np.asarray(y)
        if len(np.unique(y)) < 2:
            # 片側クラスしかない退化ケースは定数予測にフォールバック
            self._single_class = int(y[0]) if len(y) else 0
            return self
        self._single_class = None
        self.clf.fit(X, y)
        return self

    def take_proba(self, X: np.ndarray) -> np.ndarray:
        """各サンプルの P(take=1) を返す。"""
        if self._single_class is not None:
            return np.full(len(X), float(self._single_class))
        idx = list(self.clf.classes_).index(1)
        return self.clf.predict_proba(X)[:, idx]

    @property
    def feature_importances_(self) -> np.ndarray | None:
        if self._single_class is not None:
            return None
        return self.clf.feature_importances_


def simulate_with_side(
    side: np.ndarray,
    take_score: np.ndarray,
    meta: pd.DataFrame,
    *,
    threshold: float,
    cost: float,
    capital: float = 1.0,
) -> dict:
    """side 方向に、take_score>=threshold のサンプルだけ建玉してシミュレートする。

    返り値: {"metrics": dict, "equity": pd.Series, "trades": pd.DataFrame}。
    """
    ret_long = meta["ret_long"].to_numpy(dtype=float)
    times = meta.index
    rows: list[dict] = []
    for i in range(len(meta)):
        if take_score[i] < threshold:
            continue
        d = int(side[i])
        rows.append({
            "time": times[i],
            "direction": d,
            "take_score": float(take_score[i]),
            "ret_long": float(ret_long[i]),
            "pnl": capital * (d * ret_long[i] - cost),
        })

    if not rows:
        empty = pd.DataFrame(columns=["direction", "take_score", "ret_long", "pnl", "equity"])
        empty.index = pd.DatetimeIndex([], name="time")
        return {"metrics": _no_trade_metrics(), "equity": pd.Series(dtype=float), "trades": empty}

    trades = pd.DataFrame(rows).set_index("time")
    trades["equity"] = trades["pnl"].cumsum() + capital
    equity = trades["equity"].copy()
    metrics = calc_metrics(equity, [{"pnl": p} for p in trades["pnl"]], capital)
    return {"metrics": metrics, "equity": equity, "trades": trades}


def _no_trade_metrics() -> dict:
    return {
        "total_return_pct": 0.0, "sharpe_ratio": 0.0, "max_drawdown_pct": 0.0,
        "n_trades": 0, "win_rate_pct": 0.0, "profit_factor": 0.0,
    }
