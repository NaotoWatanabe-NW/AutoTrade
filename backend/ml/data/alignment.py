"""M5 を基準としたマルチスケール整列 (spec_01)。

本モジュールの最重要責務は「未来情報の混入（リーク）を構造的に防ぐ」こと。

時刻の規約:
- 各 DataFrame の index はバー *開始* 時刻（OANDA 準拠）。
- 開始時刻 T の上位足バーは T + step で *確定（close）* する。
- 基準 M5 バー（開始時刻 t）に割り当ててよいのは、t より *厳密に前* に確定した上位足のみ。
  すなわち close 時刻 (T + step) < t を満たす最新の上位足を割り当てる。
  → close 時刻が t と同時刻の上位足は「まだ確定していない」とみなし採用しない（保守的）。
"""
import pandas as pd

from ml.config import GRANULARITY_SECONDS


def align_multiscale(
    base_m5: pd.DataFrame,
    higher: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """M5 index に上位足カラムを suffix 付き (_M15, _H1 等) で結合する。

    各 M5 バー時刻 t には、close 時刻が t より厳密に前である最新の上位足を割り当てる。
    結合先が存在しない先頭部分は NaN になる（後段 spec_02 で窓掛け時に除外される想定）。
    """
    if not isinstance(base_m5.index, pd.DatetimeIndex):
        raise TypeError("base_m5.index must be a DatetimeIndex")

    result = base_m5.copy()
    base_left = pd.DataFrame(index=base_m5.index).reset_index(names="t").sort_values("t")

    for gran, hdf in higher.items():
        if gran not in GRANULARITY_SECONDS:
            raise ValueError(f"Unknown granularity: {gran}")
        if hdf.empty:
            for col in hdf.columns:
                result[f"{col}_{gran}"] = pd.NA
            continue

        step = pd.Timedelta(seconds=GRANULARITY_SECONDS[gran])
        right = hdf.add_suffix(f"_{gran}").copy()
        # 右側のキーは上位足の close 時刻（= 開始時刻 + step）
        right.insert(0, "close_time", hdf.index + step)
        right = right.sort_values("close_time")

        merged = pd.merge_asof(
            base_left,
            right,
            left_on="t",
            right_on="close_time",
            direction="backward",
            allow_exact_matches=False,  # close == t は未確定扱いで採用しない
        )
        merged = merged.set_index("t").drop(columns="close_time")
        for col in merged.columns:
            result[col] = merged[col].reindex(result.index)

    return result
