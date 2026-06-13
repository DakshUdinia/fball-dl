import logging
from datetime import datetime
from typing import Optional
from uuid import uuid4

from ..core.types import (
    TradeSignal, TradeRecord, TradeOutcome, TradeAction, PredictionOutput,
)
from ..core.database import Database
from ..core.config import Config

logger = logging.getLogger("fball-dl.learning.feedback")


class TradeRecorder:
    def __init__(self, db: Database, config: Config):
        self.db = db
        self.config = config
        self._open_trades: dict[str, TradeRecord] = {}

    def open_trade(self, signal: TradeSignal) -> TradeRecord:
        trade = TradeRecord(
            trade_id=str(uuid4()),
            signal=signal,
            entry_time=datetime.now(),
        )
        self.db.save_trade(trade)
        self._open_trades[trade.trade_id] = trade
        logger.info(
            "Trade opened: %s %s %.4f (%.2f USD)",
            trade.trade_id[:8], signal.action.value,
            signal.entry_price, signal.size_usd,
        )
        return trade

    def close_trade(
        self,
        trade_id: str,
        exit_price: float,
        pnl: float,
        outcome: TradeOutcome,
        features: Optional[dict] = None,
        prediction: Optional[dict] = None,
    ):
        mistake_weight = abs(pnl) * 5.0 if pnl < 0 else 0.0

        self.db.close_trade(
            trade_id=trade_id,
            exit_price=exit_price,
            pnl=pnl,
            outcome=outcome,
            mistake_weight=mistake_weight,
        )

        if trade_id in self._open_trades:
            trade = self._open_trades.pop(trade_id)
            trade.exit_price = exit_price
            trade.pnl = pnl
            trade.outcome = outcome
            trade.mistake_weight = mistake_weight

            if pnl < 0 and features and prediction:
                self.db.add_to_mistake_buffer(
                    trade_id=trade_id,
                    features=features,
                    prediction=prediction,
                    actual_outcome=outcome.value,
                    pnl=pnl,
                )
                logger.info("Mistake buffered: %s (PnL: %.2f)", trade_id[:8], pnl)

        logger.info(
            "Trade closed: %s pnl=%.2f outcome=%s",
            trade_id[:8], pnl, outcome.value,
        )

    def get_open_trade(self, trade_id: str) -> Optional[TradeRecord]:
        return self._open_trades.get(trade_id)

    def get_all_open_trades(self) -> list[TradeRecord]:
        return list(self._open_trades.values())

    def check_exit_conditions(
        self,
        trade: TradeRecord,
        current_price: float,
    ) -> Optional[tuple[float, float, TradeOutcome]]:
        entry = trade.signal.entry_price
        target = trade.signal.target_price
        stop = trade.signal.stop_price
        elapsed = (datetime.now() - trade.entry_time).total_seconds()

        is_long = trade.signal.action == TradeAction.BUY

        if is_long:
            if current_price >= target:
                profit = (current_price / entry - 1) * trade.signal.size_usd
                return current_price, profit, TradeOutcome.WON
            if current_price <= stop:
                loss = (current_price / entry - 1) * trade.signal.size_usd
                return current_price, loss, TradeOutcome.LOST
        else:
            if current_price <= target:
                profit = (entry / current_price - 1) * trade.signal.size_usd
                return current_price, profit, TradeOutcome.WON
            if current_price >= stop:
                loss = (entry / current_price - 1) * trade.signal.size_usd
                return current_price, loss, TradeOutcome.LOST

        if elapsed > 300:
            pnl = (current_price / entry - 1) * trade.signal.size_usd
            if not is_long:
                pnl = -pnl
            return current_price, pnl, TradeOutcome.CANCELLED

        return None
