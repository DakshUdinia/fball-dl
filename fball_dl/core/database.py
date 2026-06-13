import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from .types import (
    TradeRecord, TradeSignal, TradeAction, TradeOutcome,
    PredictionOutput, EngineMode, TrainingBackend,
)


SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token_id TEXT NOT NULL,
    condition_id TEXT,
    price_delta REAL,
    reversion_prob REAL,
    home_prob REAL,
    draw_prob REAL,
    away_prob REAL,
    inefficiency_score REAL,
    confidence REAL,
    engine_used TEXT,
    inference_ms REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    token_id TEXT NOT NULL,
    condition_id TEXT,
    action TEXT NOT NULL,
    size_usd REAL,
    entry_price REAL,
    exit_price REAL,
    target_price REAL,
    stop_price REAL,
    conviction REAL,
    reasoning TEXT,
    pnl REAL,
    outcome TEXT NOT NULL DEFAULT 'open',
    mistake_weight REAL DEFAULT 0.0,
    entry_time TEXT NOT NULL,
    exit_time TEXT
);

CREATE TABLE IF NOT EXISTS mistake_buffer (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id TEXT NOT NULL,
    features_json TEXT,
    prediction_json TEXT,
    actual_outcome TEXT,
    pnl REAL,
    weight REAL DEFAULT 3.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_registry (
    version TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    engine_type TEXT NOT NULL,
    score REAL,
    trades_trained_on INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    is_active INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS bot_config (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_token ON predictions(token_id, created_at);
CREATE INDEX IF NOT EXISTS idx_trades_outcome ON trades(outcome);
CREATE INDEX IF NOT EXISTS idx_mistake_weight ON mistake_buffer(weight DESC);
"""


class Database:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def save_prediction(
        self,
        token_id: str,
        pred: PredictionOutput,
        engine_used: str,
        inference_ms: float,
        condition_id: str = "",
    ):
        self.conn.execute(
            """INSERT INTO predictions
               (token_id, condition_id, price_delta, reversion_prob,
                home_prob, draw_prob, away_prob, inefficiency_score,
                confidence, engine_used, inference_ms, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                token_id, condition_id,
                pred.price_delta_next_60s, pred.reversion_prob_120s,
                pred.home_prob, pred.draw_prob, pred.away_prob,
                pred.inefficiency_score, pred.confidence,
                engine_used, inference_ms,
                datetime.now().isoformat(),
            ),
        )
        self.conn.commit()

    def save_trade(self, trade: TradeRecord):
        self.conn.execute(
            """INSERT OR REPLACE INTO trades
               (trade_id, token_id, condition_id, action, size_usd,
                entry_price, exit_price, target_price, stop_price,
                conviction, reasoning, pnl, outcome, mistake_weight,
                entry_time, exit_time)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                trade.trade_id, trade.signal.token_id,
                trade.signal.condition_id, trade.signal.action.value,
                trade.signal.size_usd, trade.signal.entry_price,
                trade.exit_price, trade.signal.target_price,
                trade.signal.stop_price, trade.signal.conviction,
                trade.signal.reasoning, trade.pnl,
                trade.outcome.value, trade.mistake_weight,
                trade.entry_time.isoformat(),
                trade.exit_time.isoformat() if trade.exit_time else None,
            ),
        )
        self.conn.commit()

    def close_trade(
        self, trade_id: str, exit_price: float, pnl: float,
        outcome: TradeOutcome, mistake_weight: float = 0.0,
    ):
        self.conn.execute(
            """UPDATE trades SET exit_price=?, pnl=?, outcome=?,
               mistake_weight=?, exit_time=?
               WHERE trade_id=?""",
            (
                exit_price, pnl, outcome.value,
                mistake_weight, datetime.now().isoformat(),
                trade_id,
            ),
        )
        self.conn.commit()

    def add_to_mistake_buffer(
        self, trade_id: str, features: dict, prediction: dict,
        actual_outcome: str, pnl: float,
    ):
        self.conn.execute(
            """INSERT INTO mistake_buffer
               (trade_id, features_json, prediction_json,
                actual_outcome, pnl, weight, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (
                trade_id,
                json.dumps(features),
                json.dumps(prediction),
                actual_outcome, pnl,
                abs(pnl) * 10 + 3.0,
                datetime.now().isoformat(),
            ),
        )
        self.conn.commit()

    def get_mistake_buffer(self, limit: int = 200) -> list[dict]:
        rows = self.conn.execute(
            """SELECT * FROM mistake_buffer
               ORDER BY weight DESC, created_at DESC
               LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_trades(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            """SELECT * FROM trades
               ORDER BY entry_time DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_latest_prediction(self, token_id: str) -> Optional[dict]:
        row = self.conn.execute(
            """SELECT * FROM predictions
               WHERE token_id = ?
               ORDER BY created_at DESC LIMIT 1""",
            (token_id,),
        ).fetchone()
        return dict(row) if row else None

    def register_model(
        self, version: str, path: str, engine_type: str,
        score: float = 0.0, trades_trained_on: int = 0,
    ):
        self.conn.execute(
            """INSERT OR REPLACE INTO model_registry
               (version, path, engine_type, score, trades_trained_on,
                created_at, is_active)
               VALUES (?,?,?,?,?,?,?)""",
            (
                version, path, engine_type, score, trades_trained_on,
                datetime.now().isoformat(), 0,
            ),
        )
        self.conn.commit()

    def activate_model(self, version: str):
        self.conn.execute(
            "UPDATE model_registry SET is_active = 0"
        )
        self.conn.execute(
            "UPDATE model_registry SET is_active = 1 WHERE version = ?",
            (version,),
        )
        self.conn.commit()

    def get_active_model(self) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT * FROM model_registry WHERE is_active = 1 LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def get_loss_stats(self) -> dict:
        today = datetime.now().strftime("%Y-%m-%d")
        row = self.conn.execute(
            """SELECT COALESCE(SUM(pnl), 0) as daily_pnl
               FROM trades
               WHERE outcome = 'lost'
               AND date(exit_time) = ?""",
            (today,),
        ).fetchone()
        return dict(row) if row else {"daily_pnl": 0}

    def get_recent_mistakes(self, limit: int = 20) -> list[dict]:
        rows = self.conn.execute(
            """SELECT * FROM mistake_buffer
               ORDER BY weight DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self):
        self.conn.close()
