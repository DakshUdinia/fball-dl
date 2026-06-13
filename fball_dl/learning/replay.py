import json
import logging
from collections import defaultdict
from typing import Optional

import numpy as np

from ..core.database import Database
from ..core.config import Config

logger = logging.getLogger("fball-dl.learning.replay")


class MistakeReplayBuffer:
    def __init__(self, db: Database, config: Config):
        self.db = db
        self.config = config

    def get_weighted_samples(self, limit: int = 200) -> list[dict]:
        samples = self.db.get_mistake_buffer(limit=limit)
        total_weight = sum(s.get("weight", 1.0) for s in samples)
        if total_weight == 0:
            return samples

        probs = [s.get("weight", 1.0) / total_weight for s in samples]
        indices = np.random.choice(
            len(samples),
            size=min(len(samples) * 3, limit),
            p=probs,
            replace=True,
        )
        return [samples[int(i)] for i in indices]

    def get_mistake_patterns(self) -> dict:
        mistakes = self.db.get_mistake_buffer(limit=100)
        if not mistakes:
            return {}

        patterns = defaultdict(lambda: {"count": 0, "total_pnl": 0.0, "avg_weight": 0.0})
        for m in mistakes:
            try:
                pred = json.loads(m.get("prediction_json", "{}"))
            except (json.JSONDecodeError, TypeError):
                pred = {}
            pnl = m.get("pnl", 0)

            ineff = pred.get("inefficiency_score", 0)
            rev_prob = pred.get("reversion_prob_120s", 0)

            if abs(ineff) > 0.4 and rev_prob < 0.3:
                pattern = "high_ineff_low_reversion"
            elif abs(ineff) < 0.1 and rev_prob > 0.7:
                pattern = "low_ineff_high_reversion"
            elif pnl < -0.5:
                pattern = "big_loss"
            else:
                pattern = "general"

            patterns[pattern]["count"] += 1
            patterns[pattern]["total_pnl"] += pnl
            patterns[pattern]["avg_weight"] += m.get("weight", 1.0)

        for p in patterns.values():
            if p["count"] > 0:
                p["avg_weight"] /= p["count"]

        return dict(patterns)

    def get_oversample_factor(self) -> float:
        patterns = self.get_mistake_patterns()
        if not patterns:
            return self.config.mistake_oversample_weight

        recent_loss_rate = 0
        total_mistakes = 0
        for p in patterns.values():
            total_mistakes += p["count"]
            if p["total_pnl"] < 0:
                recent_loss_rate += abs(p["total_pnl"])

        if total_mistakes == 0:
            return self.config.mistake_oversample_weight

        loss_per_trade = recent_loss_rate / max(total_mistakes, 1)
        dynamic_weight = min(5.0, max(1.5, loss_per_trade * 10))
        return dynamic_weight
