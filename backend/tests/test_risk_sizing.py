"""spec_06 リスク定率サイジングの単体テスト。"""
import pytest

from risk.position_sizing import calc_position_units


class TestCalcPositionUnits:
    def test_two_percent_rule_basic(self):
        # 残高1万 × 2% = 200 リスク。SL距離0.5 → 400 units
        units = calc_position_units(10_000, 0.02, entry_price=150.0, sl_price=149.5)
        assert units == pytest.approx(400.0)

    def test_smaller_sl_distance_gives_larger_position(self):
        wide = calc_position_units(10_000, 0.02, 150.0, 149.0)   # 距離1.0
        narrow = calc_position_units(10_000, 0.02, 150.0, 149.5)  # 距離0.5
        assert narrow == pytest.approx(2 * wide)

    def test_quote_to_account_conversion_scales_units(self):
        base = calc_position_units(10_000, 0.02, 150.0, 149.5, quote_to_account=1.0)
        scaled = calc_position_units(10_000, 0.02, 150.0, 149.5, quote_to_account=2.0)
        assert scaled == pytest.approx(base / 2)

    def test_zero_sl_distance_returns_zero(self):
        assert calc_position_units(10_000, 0.02, 150.0, 150.0) == 0.0

    def test_non_positive_balance_returns_zero(self):
        assert calc_position_units(0, 0.02, 150.0, 149.5) == 0.0
        assert calc_position_units(-100, 0.02, 150.0, 149.5) == 0.0

    def test_invalid_risk_pct_raises(self):
        with pytest.raises(ValueError):
            calc_position_units(10_000, 0.0, 150.0, 149.5)
        with pytest.raises(ValueError):
            calc_position_units(10_000, 1.5, 150.0, 149.5)
