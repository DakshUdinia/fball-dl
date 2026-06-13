import json
import logging
from datetime import datetime
from typing import Optional

import numpy as np

from ..core.types import TradeRecord, TradeOutcome
from ..core.database import Database
from ..core.config import Config

logger = logging.getLogger("fball-dl.data.labeler")


class TradeLabeler:
    def __init__(self, db: Database, config: Config):
        self.db = db
        self.config = config

    def record_trade_feedback(
        self,
        trade: TradeRecord,
        features: dict,
        prediction: dict,
    ):
        is_mistake = (
            trade.outcome == TradeOutcome.LOST or
            (trade.pnl is not None and trade.pnl < 0)
        )

        if is_mistake:
            self.db.add_to_mistake_buffer(
                trade_id=trade.trade_id,
                features=features,
                prediction=prediction,
                actual_outcome=trade.outcome.value,
                pnl=trade.pnl or 0.0,
            )
            logger.info(
                "Recorded mistake in buffer: %s (PnL: %.2f)",
                trade.trade_id, trade.pnl,
            )

    def build_training_samples(
        self,
        features_list: list[dict],
        predictions_list: list[dict],
        outcomes_list: list[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = []
        y_pd = []
        y_rev = []
        y_out = []
        y_ineff = []

        for feats, pred, outcome in zip(
            features_list, predictions_list, outcomes_list
        ):
            vec = self._feat_dict_to_array(feats)
            X.append(vec)
            y_pd.append(outcome * 0.1)
            y_rev.append(1.0 if outcome < 0 else 0.0)
            y_out.append([1, 0, 0])
            y_ineff.append(np.clip(outcome * 0.2, -1.0, 1.0))

        return (
            np.array(X, dtype=np.float32),
            np.array(y_pd, dtype=np.float32),
            np.array(y_rev, dtype=np.float32),
            np.array(y_out, dtype=np.float32),
            np.array(y_ineff, dtype=np.float32),
        )

    def _feat_dict_to_array(self, feats: dict) -> np.ndarray:
        prices = feats.get("prices", [])
        vec = np.zeros(24, dtype=np.float32)
        vec[0] = prices[-1] if prices else 0.5
        vec[1] = feats.get("price_delta_1s", 0)
        vec[9] = min(feats.get("elapsed_minute", 0) / 90.0, 1.0)
        vec[10] = np.clip(feats.get("score_diff", 0) / 5.0, -1.0, 1.0)
        vec[11] = min(feats.get("cards", 0) / 10.0, 1.0)
        vec[15] = feats.get("momentum", 0)
        vec[16] = feats.get("reversion_signal", 0)
        vec[20] = feats.get("surprise_index", 0)
        return vec
