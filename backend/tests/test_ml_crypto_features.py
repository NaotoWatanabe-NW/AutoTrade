"""build_features のクリプト固有特徴（テイカー比/ファンディング）の単体テスト。

FX パス（crypto=False）に影響しないこと、列が無ければ安全にスキップすることを確認。
"""
import numpy as np
import pandas as pd

from ml.features.feature_builder import build_features


def _crypto_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.3, n))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    vol = rng.uniform(50, 150, n)
    taker = vol * rng.uniform(0.3, 0.7, n)  # テイカー買い base
    return pd.DataFrame({
        "Open": close, "High": close + 0.5, "Low": close - 0.5, "Close": close,
        "Volume": vol, "TakerBuyBase": taker, "Funding": rng.normal(0, 1e-4, n),
    }, index=idx)


def test_crypto_flag_adds_taker_and_funding_columns():
    feat = build_features(_crypto_df(), enriched=False, crypto=True, norm_window=20)
    assert "taker_imb" in feat.columns
    assert "funding" in feat.columns


def test_taker_imbalance_is_bounded():
    feat = build_features(_crypto_df(), enriched=False, crypto=True, norm_window=20)
    ti = feat["taker_imb"].to_numpy()
    assert np.nanmax(np.abs(ti)) <= 0.5 + 1e-9


def test_funding_is_zscored_causally_no_full_sample_leak():
    # funding は因果的ローリングz-score。先頭 norm_window 未満は NaN（未来統計を使わない）。
    feat = build_features(_crypto_df(), enriched=False, crypto=True, norm_window=20)
    assert feat["funding"].iloc[:19].isna().all()
    assert feat["funding"].iloc[50:].notna().any()


def test_crypto_false_does_not_add_columns():
    feat = build_features(_crypto_df(), enriched=False, crypto=False, norm_window=20)
    assert "taker_imb" not in feat.columns
    assert "funding" not in feat.columns


def test_missing_columns_are_skipped_safely():
    # TakerBuyBase / Funding が無い通常の OHLCV で crypto=True でも壊れない
    idx = pd.date_range("2024-01-01", periods=100, freq="1h", tz="UTC")
    close = pd.Series(np.linspace(100, 101, 100), index=idx)
    df = pd.DataFrame({"Open": close, "High": close + 0.1, "Low": close - 0.1,
                       "Close": close, "Volume": 1.0}, index=idx)
    feat = build_features(df, enriched=False, crypto=True, norm_window=20)
    assert "taker_imb" not in feat.columns  # 列が無いので追加されない
    assert "funding" not in feat.columns
