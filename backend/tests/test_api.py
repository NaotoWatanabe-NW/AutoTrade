"""FastAPI エンドポイントの統合テスト。
yfinance のネットワーク呼び出しは unittest.mock でモックし、
テストをオフラインかつ高速に保つ。
"""
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from app import app
from tests.conftest import make_df

client = TestClient(app)

# テスト用のダミー DataFrame（30 本の 1h データ）
DUMMY_DF = make_df([100.0 + i for i in range(30)])


# ── ヘルスチェック ────────────────────────────────────────────────────────────

class TestHealth:
    def test_ok(self):
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json() == {"status": "ok"}


# ── 戦略一覧 ──────────────────────────────────────────────────────────────────

class TestListStrategies:
    def test_returns_eight_strategies(self):
        res = client.get("/api/backtest/strategies")
        assert res.status_code == 200
        data = res.json()
        assert len(data) == 8

    def test_strategy_keys_present(self):
        res = client.get("/api/backtest/strategies")
        keys = {s["key"] for s in res.json()}
        assert keys == {"ma_cross", "rsi", "bollinger", "grid", "atr_sl_tp",
                        "ma_rsi", "breakout_atr", "ml_gru"}

    def test_each_strategy_has_param_schema(self):
        for s in client.get("/api/backtest/strategies").json():
            assert "param_schema" in s
            assert isinstance(s["param_schema"], dict)


# ── バックテスト実行 ──────────────────────────────────────────────────────────

BASE_PAYLOAD = {
    "strategies": [{"key": "ma_cross", "params": {"short_window": 5, "long_window": 10}}],
    "pair": "USD_JPY",
    "interval": "1h",
    "start": "2025-01-01",
    "end": "2025-06-30",
    "initial_capital": 1_000_000,
    "sizing_method": "fixed",
    "atr_period": 14,
    "base_position_pct": 0.1,
    "leverage": 1.0,
}


class TestRunBacktest:
    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_single_strategy_returns_one_result(self, _mock):
        res = client.post("/api/backtest/run", json=BASE_PAYLOAD)
        assert res.status_code == 200
        assert len(res.json()["results"]) == 1

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_multiple_strategies_return_multiple_results(self, _mock):
        payload = {**BASE_PAYLOAD, "strategies": [
            {"key": "ma_cross",  "params": {"short_window": 5, "long_window": 10}},
            {"key": "rsi",       "params": {"period": 7, "overbought": 70, "oversold": 30}},
            {"key": "bollinger", "params": {"window": 10, "num_std": 2.0}},
        ]}
        res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 200
        assert len(res.json()["results"]) == 3

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_grid_strategy_accepted(self, _mock):
        payload = {**BASE_PAYLOAD, "strategies": [
            {"key": "grid", "params": {"channel_period": 20, "grid_levels": 5, "entry_zones": 1}},
        ]}
        res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 200
        assert res.json()["results"][0]["strategy"] == "Grid"

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_atr_sl_tp_strategy_accepted(self, _mock):
        payload = {**BASE_PAYLOAD, "strategies": [
            {"key": "atr_sl_tp", "params": {"short_window": 5, "long_window": 10, "sl_mult": 1.5, "tp_mult": 3.0}},
        ]}
        res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 200
        assert res.json()["results"][0]["strategy"] == "ATR SL/TP"

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_ma_rsi_strategy_accepted(self, _mock):
        payload = {**BASE_PAYLOAD, "strategies": [
            {"key": "ma_rsi", "params": {"short_window": 5, "long_window": 10, "rsi_period": 7}},
        ]}
        res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 200
        assert res.json()["results"][0]["strategy"] == "MA+RSI"

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_breakout_atr_strategy_accepted(self, _mock):
        payload = {**BASE_PAYLOAD, "strategies": [
            {"key": "breakout_atr", "params": {"breakout_period": 10, "atr_period": 7, "atr_multiplier": 1.0}},
        ]}
        res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 200
        assert res.json()["results"][0]["strategy"] == "Breakout+ATR"

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_ml_gru_strategy_accepted(self, _mock):
        """ml_gru はデータ不足(30本)でも 200 を返し、ゼロトレードになること。"""
        payload = {**BASE_PAYLOAD, "strategies": [
            {"key": "ml_gru", "params": {"threshold": 0.52, "n_splits": 2, "enriched": 0}},
        ]}
        res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 200
        result = res.json()["results"][0]
        assert result["strategy"] == "ML (GRU)"
        # データ不足で学習できないため取引が発生しない
        assert result["metrics"]["n_trades"] == 0

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_response_has_price_data(self, _mock):
        res = client.post("/api/backtest/run", json=BASE_PAYLOAD)
        body = res.json()
        assert "price_data" in body
        assert len(body["price_data"]) > 0
        assert all("date" in p and "close" in p for p in body["price_data"])

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_result_structure(self, _mock):
        res = client.post("/api/backtest/run", json=BASE_PAYLOAD)
        result = res.json()["results"][0]
        assert "strategy"     in result
        assert "metrics"      in result
        assert "equity_curve" in result
        assert "trades"       in result

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_trade_has_quantity_fields(self, _mock):
        payload = {**BASE_PAYLOAD, "strategies": [
            {"key": "ma_cross", "params": {"short_window": 3, "long_window": 5}}
        ]}
        res = client.post("/api/backtest/run", json=payload)
        trades = res.json()["results"][0]["trades"]
        if trades:
            for key in ("units", "notional", "position_size_pct"):
                assert key in trades[0]

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_atr_sizing_accepted(self, _mock):
        payload = {**BASE_PAYLOAD, "sizing_method": "atr", "atr_period": 7}
        res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 200

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_custom_leverage_accepted(self, _mock):
        payload = {**BASE_PAYLOAD, "leverage": 10.0}
        res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 200
        trades = res.json()["results"][0]["trades"]
        if trades:
            assert trades[0]["leverage"] == 10.0

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_custom_position_pct_accepted(self, _mock):
        payload = {**BASE_PAYLOAD, "base_position_pct": 0.2}
        res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 200
        trades = res.json()["results"][0]["trades"]
        if trades:
            assert abs(trades[0]["position_size_pct"] - 20.0) < 0.01

    def test_leverage_below_minimum_returns_422(self):
        payload = {**BASE_PAYLOAD, "leverage": 0.5}   # ge=1.0 に違反
        with patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF):
            res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 422

    def test_position_pct_above_maximum_returns_422(self):
        payload = {**BASE_PAYLOAD, "base_position_pct": 1.5}   # le=1.0 に違反
        with patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF):
            res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 422

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_metrics_keys(self, _mock):
        res = client.post("/api/backtest/run", json=BASE_PAYLOAD)
        metrics = res.json()["results"][0]["metrics"]
        for key in ("total_return_pct", "sharpe_ratio", "max_drawdown_pct",
                    "n_trades", "win_rate_pct", "profit_factor"):
            assert key in metrics

    @patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF)
    def test_equity_curve_items_have_date_and_equity(self, _mock):
        res = client.post("/api/backtest/run", json=BASE_PAYLOAD)
        curve = res.json()["results"][0]["equity_curve"]
        assert len(curve) > 0
        assert all("date" in p and "equity" in p for p in curve)


class TestRunBacktestErrors:
    def test_empty_strategies_returns_400(self):
        payload = {**BASE_PAYLOAD, "strategies": []}
        res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 400

    def test_unknown_strategy_key_returns_400(self):
        payload = {**BASE_PAYLOAD, "strategies": [{"key": "no_such_strategy", "params": {}}]}
        with patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF):
            res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 400

    def test_invalid_strategy_params_returns_400(self):
        payload = {**BASE_PAYLOAD, "strategies": [
            {"key": "ma_cross", "params": {"bad_param": 999}}
        ]}
        with patch("api.backtest.fetch_ohlcv", return_value=DUMMY_DF):
            res = client.post("/api/backtest/run", json=payload)
        assert res.status_code == 400

    def test_fetch_error_returns_400(self):
        with patch("api.backtest.fetch_ohlcv", side_effect=ValueError("date out of range")):
            res = client.post("/api/backtest/run", json=BASE_PAYLOAD)
        assert res.status_code == 400
        assert "date out of range" in res.json()["detail"]
