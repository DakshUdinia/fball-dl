import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..core.config import Config
from ..core.types import PredictionOutput, TradeSignal, TradeAction
from ..core.database import Database

logger = logging.getLogger("fball-dl.api.bridge")


class FballBotBridge:
    """Bridge between fball-dl and Fball-bot via shared SQLite database.

    fball-dl writes predictions and reads trade feedback from a shared DB
    that Fball-bot also accesses.
    """

    def __init__(self, config: Config):
        self.config = config
        self.db = Database(config.db_path)

    def write_prediction(
        self,
        token_id: str,
        prediction: PredictionOutput,
        engine_used: str,
        inference_ms: float,
        condition_id: str = "",
    ):
        self.db.save_prediction(
            token_id=token_id,
            pred=prediction,
            engine_used=engine_used,
            inference_ms=inference_ms,
            condition_id=condition_id,
        )

    def write_trade_signal(self, signal: TradeSignal):
        self.db.conn.execute(
            """INSERT OR REPLACE INTO bot_config (key, value)
               VALUES (?, ?)""",
            (f"signal:{signal.token_id}", json.dumps({
                "action": signal.action.value,
                "token_id": signal.token_id,
                "condition_id": signal.condition_id,
                "size_usd": signal.size_usd,
                "entry_price": signal.entry_price,
                "target_price": signal.target_price,
                "stop_price": signal.stop_price,
                "conviction": signal.conviction,
                "reasoning": signal.reasoning,
                "timestamp": datetime.now().isoformat(),
            })),
        )
        self.db.conn.commit()

    def read_trade_feedback(self, since: Optional[str] = None) -> list[dict]:
        query = "SELECT * FROM trades WHERE outcome != 'open'"
        params = []
        if since:
            query += " AND exit_time >= ?"
            params.append(since)
        query += " ORDER BY exit_time DESC LIMIT 50"
        rows = self.db.conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_pending_signals(self) -> list[dict]:
        rows = self.db.conn.execute(
            """SELECT * FROM bot_config
               WHERE key LIKE 'signal:%'
               ORDER BY rowid DESC LIMIT 10"""
        ).fetchall()
        signals = []
        for row in rows:
            try:
                signals.append(json.loads(row["value"]))
            except (json.JSONDecodeError, TypeError):
                continue
        return signals

    def get_latest_prediction(self, token_id: str) -> Optional[dict]:
        return self.db.get_latest_prediction(token_id)

    def get_daily_pnl(self) -> float:
        stats = self.db.get_loss_stats()
        return stats.get("daily_pnl", 0.0)

    def close(self):
        self.db.close()
