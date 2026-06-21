"""walk-forward 分割 (spec_03)。

時系列順に train / validation を切る（シャッフル禁止）。expanding window を採用:
学習区間を伸ばしつつ検証窓をスライドする。

train と valid の間に embargo（gap）を設ける。triple-barrier のラベルは将来 H 本を
参照するため、embargo >= H とすることで学習区間のラベルが検証区間の特徴量に
漏れ込むのを防ぐ。
"""
import numpy as np

Split = tuple[np.ndarray, np.ndarray]


def walk_forward_splits(n_samples: int, n_splits: int, embargo: int) -> list[Split]:
    """expanding window の (train_idx, valid_idx) を n_splits 個返す。

    各サンプルは時系列順に並んでいる前提（dataset.build_dataset の出力順）。
    検証窓は全体を (n_splits + 1) 等分したうちの後半 n_splits ブロック。
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if embargo < 0:
        raise ValueError("embargo must be >= 0")

    block = n_samples // (n_splits + 1)
    if block <= embargo:
        raise ValueError(
            f"サンプル数 {n_samples} が n_splits={n_splits}, embargo={embargo} に対して不足。"
            f"1ブロック={block} <= embargo では検証窓が確保できない。"
        )

    splits: list[Split] = []
    for i in range(1, n_splits + 1):
        train_end = i * block
        valid_start = train_end + embargo
        valid_end = train_end + block if i < n_splits else n_samples
        if valid_start >= valid_end:
            continue
        train_idx = np.arange(0, train_end)
        valid_idx = np.arange(valid_start, valid_end)
        splits.append((train_idx, valid_idx))

    if not splits:
        raise ValueError("有効な fold を生成できませんでした。パラメータを見直してください。")
    return splits
