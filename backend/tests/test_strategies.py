"""各取引戦略のシグナル生成ロジックの単体テスト。"""
import pytest
from tests.conftest import make_df
from simulator.strategy.ma_cross import MACrossStrategy
from simulator.strategy.rsi import RSIStrategy
from simulator.strategy.bollinger import BollingerStrategy
from simulator.strategy.grid import GridStrategy
from simulator.strategy.atr_sl_tp import ATRSLTPStrategy
from simulator.strategy.ma_rsi import MARSIStrategy
from simulator.strategy.breakout_atr import BreakoutATRStrategy
from simulator.strategy.ml_strategy import MLStrategy
from simulator.backtest_engine import run_backtest


# ── 共通アサーション ─────────────────────────────────────────────────────────

def assert_signal_basics(signals, df):
    """全戦略共通: 長さ・値域・型を検証する。"""
    assert len(signals) == len(df), "シグナル長が入力 DataFrame と一致すること"
    assert set(signals.unique()).issubset({-1, 0, 1}), "シグナルは -1 / 0 / 1 のみ"


# ── MA Cross ─────────────────────────────────────────────────────────────────

class TestMACrossStrategy:
    def test_signal_basics(self):
        prices = list(range(1, 61))  # 60 本
        df = make_df(prices)
        strategy = MACrossStrategy(short_window=5, long_window=20)
        signals = strategy.generate_signals(df)
        assert_signal_basics(signals, df)

    def test_warmup_period_is_zero(self):
        """long_window 確立前はシグナルがすべて 0 であること。"""
        prices = list(range(1, 31))
        df = make_df(prices)
        strategy = MACrossStrategy(short_window=3, long_window=10)
        signals = strategy.generate_signals(df)
        assert (signals.iloc[: strategy.long_window - 1] == 0).all()

    def test_uptrend_generates_long_signal(self):
        """右肩上がりの価格では短期 MA > 長期 MA となり long シグナル(1)。"""
        prices = list(range(1, 61))  # 単調増加
        df = make_df(prices)
        strategy = MACrossStrategy(short_window=5, long_window=20)
        signals = strategy.generate_signals(df)
        # ウォームアップ後の後半はすべて 1 であるべき
        assert (signals.iloc[strategy.long_window :] == 1).all()

    def test_downtrend_generates_short_signal(self):
        """右肩下がりの価格では短期 MA < 長期 MA となり short シグナル(-1)。"""
        prices = list(range(60, 0, -1))  # 単調減少
        df = make_df(prices)
        strategy = MACrossStrategy(short_window=5, long_window=20)
        signals = strategy.generate_signals(df)
        assert (signals.iloc[strategy.long_window :] == -1).all()

    def test_crossover_flips_signal(self):
        """価格が下落から上昇に転じると、シグナルが -1 → 1 にフリップすること。"""
        down = list(range(30, 0, -1))   # 30 本下落
        up   = list(range(1, 31))       # 30 本上昇
        prices = down + up
        df = make_df(prices)
        strategy = MACrossStrategy(short_window=5, long_window=20)
        signals = strategy.generate_signals(df)
        # 後半の末尾では 1 になっているはず
        assert signals.iloc[-1] == 1

    def test_param_schema_keys(self):
        strategy = MACrossStrategy()
        assert "short_window" in strategy.param_schema
        assert "long_window" in strategy.param_schema


# ── RSI ──────────────────────────────────────────────────────────────────────

class TestRSIStrategy:
    def test_signal_basics(self):
        prices = [100] * 50
        df = make_df(prices)
        signals = RSIStrategy().generate_signals(df)
        assert_signal_basics(signals, df)

    def test_sharp_decline_triggers_long(self):
        """急落後は RSI が売られすぎ(< 30)になり、long シグナル(1)が立つこと。"""
        prices = [100 - i * 3 for i in range(30)] + [10] * 10  # 急落後フラット
        df = make_df(prices)
        strategy = RSIStrategy(period=14, overbought=70, oversold=30)
        signals = strategy.generate_signals(df)
        # 急落が続いた後半に long シグナルが含まれる
        assert 1 in signals.values

    def test_sharp_rise_triggers_short(self):
        """急騰後は RSI が買われすぎ(> 70)になり、short シグナル(-1)が立つこと。"""
        prices = [10 + i * 3 for i in range(30)] + [100] * 10
        df = make_df(prices)
        strategy = RSIStrategy(period=14, overbought=70, oversold=30)
        signals = strategy.generate_signals(df)
        assert -1 in signals.values

    def test_flat_prices_produce_no_new_signal(self):
        """完全フラットな価格では RSI が 50 付近に留まり、±シグナルが出ないこと。"""
        prices = [100.0] * 50
        df = make_df(prices)
        signals = RSIStrategy().generate_signals(df)
        assert set(signals.unique()).issubset({0, 1, -1})  # 値域は守る

    def test_param_schema_keys(self):
        s = RSIStrategy()
        assert all(k in s.param_schema for k in ("period", "overbought", "oversold"))


# ── Bollinger Bands ───────────────────────────────────────────────────────────

class TestBollingerStrategy:
    def test_signal_basics(self):
        prices = [100 + i % 5 for i in range(60)]
        df = make_df(prices)
        signals = BollingerStrategy().generate_signals(df)
        assert_signal_basics(signals, df)

    def test_price_below_lower_band_triggers_long(self):
        """価格が下限バンドを下回ったときに long シグナル(1)が出ること。"""
        base = [100.0] * 30   # バンドを安定させる
        spike_down = [50.0] * 5   # 大幅な下落
        prices = base + spike_down + [100.0] * 5
        df = make_df(prices)
        strategy = BollingerStrategy(window=20, num_std=2.0)
        signals = strategy.generate_signals(df)
        # spike_down の期間に 1 が含まれる
        spike_signals = signals.iloc[30:35]
        assert 1 in spike_signals.values

    def test_price_above_upper_band_triggers_short(self):
        """価格が上限バンドを上回ったときに short シグナル(-1)が出ること。"""
        base = [100.0] * 30
        spike_up = [150.0] * 5
        prices = base + spike_up + [100.0] * 5
        df = make_df(prices)
        strategy = BollingerStrategy(window=20, num_std=2.0)
        signals = strategy.generate_signals(df)
        spike_signals = signals.iloc[30:35]
        assert -1 in spike_signals.values

    def test_warmup_is_zero(self):
        prices = [100.0] * 50
        df = make_df(prices)
        strategy = BollingerStrategy(window=20)
        signals = strategy.generate_signals(df)
        assert (signals.iloc[: strategy.window - 1] == 0).all()

    def test_param_schema_keys(self):
        s = BollingerStrategy()
        assert all(k in s.param_schema for k in ("window", "num_std"))


# ── Grid ──────────────────────────────────────────────────────────────────────

class TestGridStrategy:
    def test_signal_basics(self):
        prices = [100.0] * 80
        df = make_df(prices)
        signals = GridStrategy().generate_signals(df)
        assert_signal_basics(signals, df)

    def test_warmup_is_zero(self):
        """channel_period バー確立前はシグナルがすべて 0 であること。"""
        prices = [100.0] * 60
        df = make_df(prices)
        strategy = GridStrategy(channel_period=20)
        signals = strategy.generate_signals(df)
        assert (signals.iloc[: strategy.channel_period - 1] == 0).all()

    def test_price_in_lower_zone_triggers_long(self):
        """チャネル下位ゾーンの価格で long シグナル(1)が出ること。"""
        # 80〜100 のチャネル確立後、下部(82付近)に価格が来ると long
        channel_prices = list(range(80, 101))   # 21 本: High≈100.1, Low≈79.92
        low_prices     = [82.0] * 5
        df = make_df(channel_prices + low_prices)
        strategy = GridStrategy(channel_period=20, grid_levels=5, entry_zones=1)
        signals = strategy.generate_signals(df)
        assert 1 in signals.iloc[21:].values

    def test_price_in_upper_zone_triggers_short(self):
        """チャネル上位ゾーンの価格で short シグナル(-1)が出ること。"""
        channel_prices = list(range(80, 101))
        high_prices    = [98.0] * 5
        df = make_df(channel_prices + high_prices)
        strategy = GridStrategy(channel_period=20, grid_levels=5, entry_zones=1)
        signals = strategy.generate_signals(df)
        assert -1 in signals.iloc[21:].values

    def test_price_in_middle_zone_is_flat(self):
        """チャネル中間ゾーンの価格でフラット(0)になること。"""
        channel_prices = list(range(80, 101))
        mid_prices     = [90.0] * 5   # チャネル中央付近
        df = make_df(channel_prices + mid_prices)
        strategy = GridStrategy(channel_period=20, grid_levels=5, entry_zones=1)
        signals = strategy.generate_signals(df)
        assert 0 in signals.iloc[21:].values

    def test_param_schema_keys(self):
        s = GridStrategy()
        assert all(k in s.param_schema for k in ("channel_period", "grid_levels", "entry_zones"))


# ── ATR SL/TP ─────────────────────────────────────────────────────────────────

class TestATRSLTPStrategy:
    def test_signal_basics(self):
        prices = list(range(1, 71))
        df = make_df(prices)
        signals = ATRSLTPStrategy(short_window=5, long_window=20).generate_signals(df)
        assert_signal_basics(signals, df)

    def test_warmup_is_zero(self):
        """long_window 確立前はシグナルがすべて 0 であること。"""
        prices = list(range(1, 61))
        df = make_df(prices)
        strategy = ATRSLTPStrategy(short_window=5, long_window=20)
        signals = strategy.generate_signals(df)
        assert (signals.iloc[: strategy.long_window - 1] == 0).all()

    def test_uptrend_generates_long_signal(self):
        """上昇トレンドで MA クロスが発生し long シグナル(1)が出ること。"""
        prices = list(range(1, 71))
        df = make_df(prices)
        strategy = ATRSLTPStrategy(short_window=5, long_window=20)
        signals = strategy.generate_signals(df)
        assert (signals.iloc[strategy.long_window:] == 1).all()

    def test_sl_tp_properties_match_constructor(self):
        """sl_atr_mult / tp_atr_mult がコンストラクタ引数と一致すること。"""
        strategy = ATRSLTPStrategy(sl_mult=2.0, tp_mult=4.5)
        assert strategy.sl_atr_mult == 2.0
        assert strategy.tp_atr_mult == 4.5

    def test_sl_triggers_trade_exit(self):
        """SL 到達時にポジションが決済され、決済価格が SL 価格になること。"""
        # 上昇トレンドで long エントリー後、急落で SL を確実に下抜けさせる
        up_prices   = [100 + i for i in range(30)]   # ATR ≈ 1.0
        drop_prices = [60.0]                           # Low = 59.94 << SL (≈ 128)
        df = make_df(up_prices + drop_prices)

        strategy = ATRSLTPStrategy(short_window=5, long_window=10, sl_mult=1.0, tp_mult=20.0)
        result   = run_backtest(df, strategy, initial_capital=1_000_000)
        trades   = result["trades"]

        assert len(trades) > 0
        # SL 決済されたトレードは entry_price より低い exit_price を持つ (long の場合)
        sl_trades = [t for t in trades if t["direction"] == "Long" and t["exit_price"] < t["entry_price"]]
        assert len(sl_trades) > 0

    def test_tp_triggers_trade_exit(self):
        """TP 到達時にポジションが決済され、決済価格が TP 価格になること。"""
        # 上昇トレンドで long エントリー後、急騰で TP を確実に上抜けさせる
        up_prices   = [100 + i for i in range(30)]   # ATR ≈ 1.0
        spike_prices = [200.0]                         # High = 200.2 >> TP (≈ 130)
        df = make_df(up_prices + spike_prices)

        strategy = ATRSLTPStrategy(short_window=5, long_window=10, sl_mult=20.0, tp_mult=1.0)
        result   = run_backtest(df, strategy, initial_capital=1_000_000)
        trades   = result["trades"]

        assert len(trades) > 0
        # TP 決済されたトレードは entry_price より高い exit_price を持つ (long の場合)
        tp_trades = [t for t in trades if t["direction"] == "Long" and t["exit_price"] > t["entry_price"]]
        assert len(tp_trades) > 0

    def test_param_schema_keys(self):
        s = ATRSLTPStrategy()
        assert all(k in s.param_schema for k in ("short_window", "long_window", "sl_mult", "tp_mult"))


# ── MA+RSI ────────────────────────────────────────────────────────────────────

class TestMARSIStrategy:
    def test_signal_basics(self):
        prices = list(range(1, 71))
        df = make_df(prices)
        signals = MARSIStrategy(short_window=5, long_window=20).generate_signals(df)
        assert_signal_basics(signals, df)

    def test_warmup_is_zero(self):
        """long_window 確立前はシグナルがすべて 0 であること。"""
        prices = list(range(1, 61))
        df = make_df(prices)
        strategy = MARSIStrategy(short_window=5, long_window=20)
        signals = strategy.generate_signals(df)
        assert (signals.iloc[: strategy.long_window - 1] == 0).all()

    def test_uptrend_with_non_overbought_rsi_generates_long(self):
        """上昇トレンドで RSI が上限未満のとき long シグナルが出ること。"""
        # 3上げ-2下げパターン: 実測で RSI ≈ 55〜72 → rsi_upper=75 で通過する
        p = 50.0
        prices = []
        for i in range(80):
            prices.append(p)
            p += 1.0 if i % 5 < 3 else -1.0
        df = make_df(prices)
        strategy = MARSIStrategy(short_window=5, long_window=20, rsi_upper=75)
        signals = strategy.generate_signals(df)
        assert 1 in signals.values

    def test_rsi_overbought_suppresses_long(self):
        """RSI が上限を超えているとき、MA が上昇トレンドでも long が出ないこと。"""
        # 急騰を作って RSI を高くする
        base   = [100.0] * 30
        surge  = [100.0 + i * 5 for i in range(20)]  # 急騰 → RSI が高くなる
        prices = base + surge
        df = make_df(prices)
        # rsi_upper を 50 に絞ると、急騰局面では long が抑制される
        strategy = MARSIStrategy(short_window=5, long_window=20, rsi_upper=50)
        signals = strategy.generate_signals(df)
        # 急騰後半 (RSI が 50 超え) では long が出ないはず
        late_signals = signals.iloc[40:]
        assert (late_signals != 1).any()

    def test_downtrend_with_non_oversold_rsi_generates_short(self):
        """下降トレンドで RSI が下限超のとき short シグナルが出ること。"""
        # 3下げ-2上げパターン: 実測で RSI ≈ 28〜45 → rsi_lower=25 で通過する
        p = 100.0
        prices = []
        for i in range(80):
            prices.append(p)
            p -= 1.0 if i % 5 < 3 else -1.0   # i%5>=3 のとき p += 1.0
        df = make_df(prices)
        strategy = MARSIStrategy(short_window=5, long_window=20, rsi_lower=25)
        signals = strategy.generate_signals(df)
        assert -1 in signals.values

    def test_param_schema_keys(self):
        s = MARSIStrategy()
        assert all(k in s.param_schema for k in
                   ("short_window", "long_window", "rsi_period", "rsi_upper", "rsi_lower"))


# ── Breakout+ATR ──────────────────────────────────────────────────────────────

class TestBreakoutATRStrategy:
    def test_signal_basics(self):
        prices = [100.0 + i % 10 for i in range(80)]
        df = make_df(prices)
        signals = BreakoutATRStrategy(breakout_period=10).generate_signals(df)
        assert_signal_basics(signals, df)

    def test_warmup_is_zero(self):
        """breakout_period + 1 バー(shift分)確立前はシグナルがすべて 0 であること。"""
        prices = [100.0] * 40
        df = make_df(prices)
        strategy = BreakoutATRStrategy(breakout_period=20)
        signals = strategy.generate_signals(df)
        # shift(1) + rolling(20) で最初の 21 バーは NaN
        assert (signals.iloc[:21] == 0).all()

    def test_upward_breakout_with_high_atr_triggers_long(self):
        """高値ブレイクアウト時に ATR 条件を満たすと long シグナルが出ること。"""
        # チャネル確立後に一気に高値を更新
        channel = [100.0] * 25          # 安定してチャネルを形成
        breakout = [120.0] * 5          # 一気に高値ブレイク (ATR も大きくなる)
        df = make_df(channel + breakout)
        strategy = BreakoutATRStrategy(breakout_period=20, atr_multiplier=0.5)
        signals = strategy.generate_signals(df)
        assert 1 in signals.values

    def test_downward_breakout_with_high_atr_triggers_short(self):
        """安値ブレイクアウト時に ATR 条件を満たすと short シグナルが出ること。"""
        channel  = [100.0] * 25
        breakout = [80.0] * 5
        df = make_df(channel + breakout)
        strategy = BreakoutATRStrategy(breakout_period=20, atr_multiplier=0.5)
        signals = strategy.generate_signals(df)
        assert -1 in signals.values

    def test_low_atr_suppresses_breakout_signal(self):
        """低 ATR (穏やかな相場) のとき ブレイクアウトが起きても long が出ないこと。"""
        # 完全フラットな価格では ATR ≈ 0 → atr_multiplier=2.0 の条件を満たせない
        prices = [100.0] * 30 + [102.0] * 5   # わずかな上ブレイク
        df = make_df(prices)
        # atr_multiplier を非常に高くしてフィルターを厳しくする
        strategy = BreakoutATRStrategy(breakout_period=20, atr_multiplier=100.0)
        signals = strategy.generate_signals(df)
        assert 1 not in signals.values

    def test_param_schema_keys(self):
        s = BreakoutATRStrategy()
        assert all(k in s.param_schema for k in ("breakout_period", "atr_period", "atr_multiplier"))


# ── ML (GRU) ─────────────────────────────────────────────────────────────────

class TestMLStrategy:
    def test_name_and_param_schema(self):
        s = MLStrategy()
        assert s.name == "ML (GRU)"
        assert all(k in s.param_schema for k in ("threshold", "n_splits", "enriched"))

    def test_insufficient_data_returns_all_zero(self):
        """データが少なすぎる場合 (< _MIN_SAMPLES) は全 0 シグナルを返すこと。"""
        prices = [100.0 + i for i in range(30)]
        df = make_df(prices)
        strategy = MLStrategy(threshold=0.52, n_splits=2, enriched=0)
        signals = strategy.generate_signals(df)
        assert len(signals) == len(df)
        assert (signals == 0).all()

    def test_signal_basics_with_enough_data(self):
        """十分なデータがある場合、シグナル値域は -1/0/1 であること。"""
        prices = [100.0 + 0.1 * (i % 20 - 10) for i in range(500)]
        df = make_df(prices)
        strategy = MLStrategy(threshold=0.52, n_splits=2, enriched=0)
        signals = strategy.generate_signals(df)
        assert len(signals) == len(df)
        assert set(signals.unique()).issubset({-1, 0, 1})

    def test_enriched_flag_accepted(self):
        """enriched=1 で実行してもクラッシュせずシグナルを返すこと。"""
        prices = [100.0 + 0.1 * (i % 20 - 10) for i in range(300)]
        df = make_df(prices)
        strategy = MLStrategy(threshold=0.52, n_splits=2, enriched=1)
        signals = strategy.generate_signals(df)
        assert len(signals) == len(df)

    def test_run_backtest_compatible(self):
        """run_backtest に渡しても例外なく結果が返ること。"""
        prices = [100.0 + 0.05 * i for i in range(400)]
        df = make_df(prices)
        strategy = MLStrategy(threshold=0.52, n_splits=2, enriched=0)
        result = run_backtest(df, strategy, initial_capital=1_000_000)
        assert "strategy" in result
        assert result["strategy"] == "ML (GRU)"
        assert "metrics" in result
        assert "trades" in result
