from .ma_cross import MACrossStrategy
from .rsi import RSIStrategy
from .bollinger import BollingerStrategy
from .grid import GridStrategy
from .atr_sl_tp import ATRSLTPStrategy
from .ma_rsi import MARSIStrategy
from .breakout_atr import BreakoutATRStrategy
from .ml_strategy import MLStrategy

STRATEGIES = {
    "ma_cross":      MACrossStrategy,
    "rsi":           RSIStrategy,
    "bollinger":     BollingerStrategy,
    "grid":          GridStrategy,
    "atr_sl_tp":     ATRSLTPStrategy,
    "ma_rsi":        MARSIStrategy,
    "breakout_atr":  BreakoutATRStrategy,
    "ml_gru":        MLStrategy,
}
