import asyncio
import logging
from datetime import datetime, timedelta
from typing import Optional

from ..core.config import Config, TrainingBackend
from ..core.database import Database
from ..model.engine import detect_environment

logger = logging.getLogger("fball-dl.learning.scheduler")


class LearningScheduler:
    def __init__(self, config: Config, db: Database):
        self.config = config
        self.db = db
        self._last_train_time: Optional[datetime] = None
        self._running = False
        self._task: Optional[asyncio.Task] = None

    async def run(self):
        self._running = True
        logger.info(
            "Learning scheduler started (backend=%s, interval=%dd)",
            self.config.training_backend.value,
            self.config.retrain_interval_days,
        )

        while self._running:
            now = datetime.now()
            should_train = (
                self._last_train_time is None or
                (now - self._last_train_time).days >= self.config.retrain_interval_days
            )

            if should_train:
                await self._try_fine_tune()

            await asyncio.sleep(3600)

    async def _try_fine_tune(self):
        trade_count = len(self.db.get_recent_trades(limit=1000))
        if trade_count < self.config.retrain_min_samples:
            logger.info(
                "Not enough trades for fine-tune (%d < %d)",
                trade_count, self.config.retrain_min_samples,
            )
            return

        env = detect_environment()
        has_torch = env.get("pytorch", False)

        if self.config.training_backend == TrainingBackend.LOCAL and has_torch:
            from ..model.train import fine_tune
            logger.info("Starting local fine-tune on %d trades...", trade_count)
            result = await asyncio.to_thread(
                fine_tune, self.db, self.config, "v1"
            )
            if result:
                self._last_train_time = datetime.now()
                logger.info("Fine-tune complete: %s", result)
        elif self.config.training_backend == TrainingBackend.PRETRAINED:
            logger.info("Pretrained mode — skipping local fine-tune")
            self._last_train_time = datetime.now()
        else:
            logger.info(
                "Fine-tune skipped (colab mode or no pytorch). "
                "Run notebooks/train_colab.ipynb manually."
            )
            if not has_torch:
                logger.info("Tip: install torch for automatic local fine-tuning")

    def notify_trade_closed(self):
        trade_count = len(self.db.get_recent_trades(limit=1000))
        if trade_count >= self.config.retrain_min_samples and self._last_train_time:
            elapsed = (datetime.now() - self._last_train_time).days
            if elapsed >= self.config.retrain_interval_days:
                logger.info("Trade count threshold reached, triggering fine-tune check")

    def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
