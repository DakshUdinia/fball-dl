#!/usr/bin/env python3
import asyncio
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.layout import Layout
from rich.panel import Panel
from rich.text import Text

from .core.config import Config, load_config
from .core.database import Database
from .core.types import PredictionOutput, EngineMode
from .model.inference import InferenceEngine
from .data.buffer import FeatureBuffer
from .data.collector import MarketDataCollector, GameDataCollector
from .strategy.orchestrator import StrategyOrchestrator
from .learning.feedback import TradeRecorder
from .learning.scheduler import LearningScheduler
from .api.bridge import FballBotBridge

_LOG_DIR = Path(__file__).parent.parent
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(str(_LOG_DIR / "fball-dl.log")),
    ],
)
logger = logging.getLogger("fball-dl")
console = Console()


class FballDL:
    def __init__(self, config: Config):
        self.config = config
        self.db = Database(config.db_path)
        self.inference = InferenceEngine(config)
        self.collector_market = MarketDataCollector(config)
        self.collector_game = GameDataCollector(config)
        self.orchestrator = StrategyOrchestrator(config, self.db)
        self.recorder = TradeRecorder(self.db, config)
        self.scheduler = LearningScheduler(config, self.db)
        self.bridge = FballBotBridge(config)
        self.buffers: dict[str, FeatureBuffer] = {}
        self._active_tokens: list[str] = []
        self._running = False
        self._stats = {
            "inferences": 0,
            "signals": 0,
            "trades": 0,
            "avg_inference_ms": 0.0,
            "start_time": datetime.now(),
        }

    async def run(self):
        self._running = True
        logger.info(
            "fball-dl started (engine: %s, mode: %s)",
            self.inference.engine_name,
            self.config.engine_mode.value,
        )
        console.print("[bold cyan]fball-dl[/bold cyan] — Deep Learning Intelligence Layer[/bold cyan]")
        console.print(f"Engine: [green]{self.inference.engine_name}[/green] | Interval: {self.config.inference_interval_s}s")

        scheduler_task = asyncio.create_task(self.scheduler.run())

        try:
            with Live(self._render_dashboard(), refresh_per_second=4, screen=False) as live:
                while self._running:
                    await self._cycle()
                    live.update(self._render_dashboard())
                    await asyncio.sleep(self.config.inference_interval_s)
        except KeyboardInterrupt:
            logger.info("Shutting down...")
        finally:
            self._running = False
            scheduler_task.cancel()
            await self._cleanup()

    async def _cycle(self):
        fixtures = await self.collector_game.fetch_live_fixtures()
        active_tokens = self._resolve_tokens(fixtures)

        for token_id in active_tokens:
            await self._process_token(token_id)

        self._check_closed_trades()

    async def _process_token(self, token_id: str):
        if token_id not in self.buffers:
            self.buffers[token_id] = FeatureBuffer(
                sequence_length=self.config.sequence_length,
                feature_count=self.config.feature_count,
            )

        market = await self.collector_market.fetch_market_state(token_id)
        if market is None:
            return

        self.buffers[token_id].update(market=market)

        if len(self.buffers[token_id]) < self.config.sequence_length:
            return

        features = self.buffers[token_id].get_sequence()
        prediction, elapsed_ms = self.inference.predict(features)

        self._update_stats(elapsed_ms)
        self.bridge.write_prediction(
            token_id=token_id,
            prediction=prediction,
            engine_used=self.inference.engine_name,
            inference_ms=elapsed_ms,
        )

        if prediction.confidence > 0.3:
            strategy_name, conviction, size_mod = self.orchestrator.select_strategy(
                prediction, market, None,
            )
            signal = self.orchestrator.build_trade_signal(
                prediction, market, strategy_name, conviction, size_mod,
            )
            if signal:
                self.bridge.write_trade_signal(signal)
                self._stats["signals"] += 1

    def _resolve_tokens(self, fixtures: list[dict]) -> list[str]:
        if not fixtures:
            return self._active_tokens

        tokens = []
        for f in fixtures:
            condition_id = str(f.get("fixture", {}).get("id", ""))
            if condition_id:
                tokens.append(condition_id)

        self._active_tokens = tokens[:self.config.max_concurrent_matches]
        return self._active_tokens

    def _check_closed_trades(self):
        feedback = self.bridge.read_trade_feedback()
        for fb in feedback:
            if fb["outcome"] != "open" and fb.get("pnl") is not None:
                logger.debug("Tracked closed trade: %s pnl=%.2f", fb["trade_id"][:8], fb["pnl"])

    def _update_stats(self, inference_ms: float):
        self._stats["inferences"] += 1
        n = self._stats["inferences"]
        self._stats["avg_inference_ms"] = (
            self._stats["avg_inference_ms"] * (n - 1) + inference_ms
        ) / n

    def _render_dashboard(self) -> Panel:
        elapsed = (datetime.now() - self._stats["start_time"]).total_seconds()
        lines = [
            f"Engine: [green]{self.inference.engine_name}[/green]",
            f"Inferences: [cyan]{self._stats['inferences']}[/cyan]",
            f"Signals: [yellow]{self._stats['signals']}[/yellow]",
            f"Avg inference: [magenta]{self._stats['avg_inference_ms']:.2f}ms[/magenta]",
            f"Uptime: [dim]{elapsed:.0f}s[/dim]",
            f"Active tokens: [cyan]{len(self._active_tokens)}[/cyan]",
            f"Buffered sequences: [cyan]{sum(len(b) for b in self.buffers.values())}[/cyan]",
        ]
        for tid in self._active_tokens[:5]:
            pred = self.bridge.get_latest_prediction(tid)
            if pred:
                lines.append(
                    f"  {tid[:8]}... | "
                    f"Δ:{pred['price_delta']:.3f} "
                    f"R:{pred['reversion_prob']:.2f} "
                    f"I:{pred['inefficiency_score']:.2f}"
                )
        return Panel(
            Text("\n".join(lines)),
            title="[bold cyan]fball-dl Live[/bold cyan]",
            border_style="cyan",
        )

    async def _cleanup(self):
        await self.collector_market.close()
        await self.collector_game.close()
        self.bridge.close()
        self.db.close()
        logger.info("Cleanup complete")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="fball-dl — Deep Learning Intelligence Layer")
    parser.add_argument("--setup", action="store_true", help="Run setup wizard")
    parser.add_argument("--config", type=str, default=None, help="Path to .env config")
    parser.add_argument("--status", action="store_true", help="Quick status display")
    args = parser.parse_args()

    if args.setup:
        from .setup_wizard import run_setup
        run_setup(args.config)
        return

    config = load_config(args.config)

    if args.status:
        console.print("[bold cyan]fball-dl Status[/bold cyan]")
        console.print(f"Engine mode: {config.engine_mode.value}")
        console.print(f"Training backend: {config.training_backend.value}")
        console.print(f"Paper trading: {config.paper_trading}")
        console.print(f"DB: {config.db_path}")
        console.print(f"Model dir: {config.model_dir}")
        return

    app = FballDL(config)
    asyncio.run(app.run())


if __name__ == "__main__":
    main()
