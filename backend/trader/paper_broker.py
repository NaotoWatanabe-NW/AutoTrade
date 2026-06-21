"""ペーパー（シミュレーション）ブローカー (spec_06)。

実ブローカーの代わりにメモリ上で建玉・OCO ブラケット評価・約定・残高更新を行う実装。
バックテスト/ペーパートレードに使い、実 OANDA/MT5 アダプタは同一 Broker IF で後日。
"""
from datetime import datetime

from trader.broker import Bar, ClosedTrade, ExitReason, Position, Side


class PaperBroker:
    """価格進行に対して SL/TP を評価するシミュレーションブローカー。

    spread はクォート価格単位の往復コスト近似。建玉時に不利側へ spread/2、
    決済時にも不利側へ spread/2 を適用する。
    """

    def __init__(self, balance: float, *, spread: float = 0.0):
        self._balance = balance
        self.spread = spread
        self._positions: dict[int, Position] = {}
        self._next_id = 1
        self.closed_trades: list[ClosedTrade] = []

    def get_balance(self) -> float:
        return self._balance

    def open_bracket(
        self,
        pair: str,
        side: Side,
        units: float,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        open_time: datetime,
    ) -> Position:
        # 成行の不利約定: 買いは高く、売りは安く約定
        fill = entry_price + side.sign * self.spread / 2
        pos = Position(
            id=self._next_id,
            pair=pair,
            side=side,
            units=units,
            entry_price=fill,
            sl=sl_price,
            tp=tp_price,
            open_time=open_time,
        )
        self._positions[pos.id] = pos
        self._next_id += 1
        return pos

    def on_bar(self, pair: str, bar: Bar) -> list[ClosedTrade]:
        closed: list[ClosedTrade] = []
        for pos in [p for p in self._positions.values() if p.pair == pair]:
            hit = self._check_bracket(pos, bar)
            if hit is not None:
                reason, price = hit
                closed.append(self.close_position(pos.id, price, bar.time, reason))
        return closed

    def _check_bracket(self, pos: Position, bar: Bar):
        """到達したバリアを (reason, price) で返す。SL を優先（保守的）。"""
        if pos.side is Side.LONG:
            if bar.low <= pos.sl:
                return ExitReason.SL, pos.sl
            if bar.high >= pos.tp:
                return ExitReason.TP, pos.tp
        else:  # SHORT
            if bar.high >= pos.sl:
                return ExitReason.SL, pos.sl
            if bar.low <= pos.tp:
                return ExitReason.TP, pos.tp
        return None

    def close_position(
        self, position_id: int, price: float, time: datetime, reason: ExitReason
    ) -> ClosedTrade:
        pos = self._positions.pop(position_id)
        # 決済の不利約定: 買い建ての決済(売り)は安く、売り建ての決済(買い)は高く
        exit_fill = price - pos.side.sign * self.spread / 2
        pnl = pos.side.sign * (exit_fill - pos.entry_price) * pos.units
        self._balance += pnl
        trade = ClosedTrade(
            position_id=pos.id,
            pair=pos.pair,
            side=pos.side,
            units=pos.units,
            entry_price=pos.entry_price,
            exit_price=exit_fill,
            open_time=pos.open_time,
            close_time=time,
            pnl=pnl,
            reason=reason,
        )
        self.closed_trades.append(trade)
        return trade

    def list_open_positions(self, pair: str | None = None) -> list[Position]:
        return [
            p for p in self._positions.values() if pair is None or p.pair == pair
        ]
