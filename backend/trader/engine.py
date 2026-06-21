"""発注エンジン (spec_06)。

成行エントリー + ブローカー側 OCO ブラケット(SL/TP) + H 本での時間決済を行い、
リスク定率(2%ルール)でポジションサイズを決める。Broker IF にのみ依存し、
ペーパー/実ブローカーのいずれでも動く。
"""
from dataclasses import dataclass, field

from risk.position_sizing import calc_position_units
from trader.broker import Bar, Broker, ClosedTrade, ExitReason, Position, Side


@dataclass
class EngineConfig:
    risk_pct: float = 0.02
    horizon: int = 24          # 時間決済までの保有バー数（triple-barrier の H に対応）
    sl_atr_mult: float = 1.5   # SL = entry ∓ sl_atr_mult * ATR
    tp_atr_mult: float = 3.0   # TP = entry ± tp_atr_mult * ATR
    one_position_per_pair: bool = True
    quote_to_account: float = 1.0


@dataclass
class StepResult:
    closed: list[ClosedTrade] = field(default_factory=list)
    opened: Position | None = None


class TradingEngine:
    def __init__(self, broker: Broker, config: EngineConfig | None = None):
        self.broker = broker
        self.config = config or EngineConfig()
        self._bar_index: dict[str, int] = {}
        self._open_index: dict[int, int] = {}  # position_id -> 建玉時のバー番号

    def process_bar(
        self, pair: str, bar: Bar, signal: Side | None, atr: float
    ) -> StepResult:
        """1バー分を処理する。SL/TP約定 → 時間決済 → 新規エントリーの順。"""
        result = StepResult()
        idx = self._bar_index.get(pair, 0) + 1
        self._bar_index[pair] = idx

        # 1) ブラケット(SL/TP)約定を反映
        for ct in self.broker.on_bar(pair, bar):
            self._open_index.pop(ct.position_id, None)
            result.closed.append(ct)

        # 2) 時間決済: H 本以上保有したポジションを成行クローズ
        for pos in self.broker.list_open_positions(pair):
            age = idx - self._open_index.get(pos.id, idx)
            if age >= self.config.horizon:
                ct = self.broker.close_position(
                    pos.id, bar.close, bar.time, ExitReason.TIME
                )
                self._open_index.pop(pos.id, None)
                result.closed.append(ct)

        # 3) 新規エントリー
        if self._should_enter(pair, signal, atr):
            result.opened = self._open(pair, bar, signal, atr, idx)

        return result

    def _should_enter(self, pair: str, signal: Side | None, atr: float) -> bool:
        if signal is None or atr <= 0:
            return False
        if self.config.one_position_per_pair and self.broker.list_open_positions(pair):
            return False
        return True

    def _open(
        self, pair: str, bar: Bar, side: Side, atr: float, idx: int
    ) -> Position | None:
        entry = bar.close
        sl = entry - side.sign * self.config.sl_atr_mult * atr
        tp = entry + side.sign * self.config.tp_atr_mult * atr
        units = calc_position_units(
            self.broker.get_balance(),
            self.config.risk_pct,
            entry,
            sl,
            quote_to_account=self.config.quote_to_account,
        )
        if units <= 0:
            return None
        pos = self.broker.open_bracket(pair, side, units, entry, sl, tp, bar.time)
        self._open_index[pos.id] = idx
        return pos
