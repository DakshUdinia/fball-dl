import json
import logging
from typing import Optional

from ..core.types import (
    PredictionOutput, TradeSignal, TradeAction,
    MarketState, GameState, TradeRecord,
)
from ..core.database import Database
from ..core.config import Config
from .prompts import STRATEGY_SELECTION_PROMPT, TRADE_REVIEW_PROMPT

logger = logging.getLogger("fball-dl.strategy")


class StrategyOrchestrator:
    def __init__(self, config: Config, db: Database):
        self.config = config
        self.db = db
        self._gemini_client = None
        self._setup_gemini()

    def _setup_gemini(self):
        if not self.config.gemini_api_key:
            logger.warning("No GEMINI_API_KEY set. Strategy selection disabled.")
            return
        try:
            from google import genai
            self._gemini_client = genai.Client(api_key=self.config.gemini_api_key)
            logger.info("Gemini client initialized")
        except ImportError:
            logger.warning("google-genai not installed. Strategy selection disabled.")

    def select_strategy(
        self,
        prediction: PredictionOutput,
        market: Optional[MarketState],
        game: Optional[GameState],
    ) -> tuple[str, float, float]:
        if self._gemini_client is None:
            return self._fallback_strategy(prediction)

        context = self._build_context(prediction, market, game)
        try:
            response = self._gemini_client.models.generate_content(
                model="gemini-2.0-flash",
                contents=context,
            )
            result = self._parse_gemini_response(response.text)
            if result:
                logger.info(
                    "Gemini selected: %s (conviction: %.2f)",
                    result[0], result[1],
                )
                return result
        except Exception as e:
            logger.warning("Gemini strategy call failed: %s", e)

        return self._fallback_strategy(prediction)

    def review_trade(self, trade: TradeRecord):
        if self._gemini_client is None:
            return

        mistakes = self.db.get_recent_mistakes(limit=5)
        mistakes_text = json.dumps(mistakes, indent=2) if mistakes else "None"

        prompt = TRADE_REVIEW_PROMPT.format(
            strategy=trade.signal.reasoning or "unknown",
            entry_price=trade.signal.entry_price,
            prediction=json.dumps({
                "price_delta": trade.signal.prediction.price_delta_next_60s,
                "reversion": trade.signal.prediction.reversion_prob_120s,
                "outcome_probs": [
                    trade.signal.prediction.home_prob,
                    trade.signal.prediction.draw_prob,
                    trade.signal.prediction.away_prob,
                ],
                "inefficiency": trade.signal.prediction.inefficiency_score,
            }),
            outcome=trade.outcome.value,
            pnl=trade.pnl,
            mistakes=mistakes_text,
        )

        try:
            response = self._gemini_client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
            )
            logger.debug("Trade review: %s", response.text[:200])
        except Exception as e:
            logger.debug("Gemini trade review failed: %s", e)

    def _build_context(
        self,
        prediction: PredictionOutput,
        market: Optional[MarketState],
        game: Optional[GameState],
    ) -> str:
        recent_trades = self.db.get_recent_trades(limit=10)
        mistakes = self.db.get_recent_mistakes(limit=5)

        return f"""{STRATEGY_SELECTION_PROMPT}

### Current DL Predictions
- Price Delta (next 60s): {prediction.price_delta_next_60s:.4f}
- Reversion Probability (next 120s): {prediction.reversion_prob_120s:.3f}
- Outcome Probs: H={prediction.home_prob:.3f} D={prediction.draw_prob:.3f} A={prediction.away_prob:.3f}
- Inefficiency Score: {prediction.inefficiency_score:.3f}
- Confidence: {prediction.confidence:.3f}

### Market Context
- Current Price: {market.current_price if market else 'N/A'}
- Spread: {market.spread if market else 'N/A'}
- Volume: {market.volume_24h if market else 'N/A'}
- Bid/Ask Volume: {market.bid_volume if market else 0}/{market.ask_volume if market else 0}

### Game State
- Score: {game.home_score if game else 0}-{game.away_score if game else 0}
- Minute: {game.elapsed_minute if game else 0}'
- Cards: R={game.red_cards_home if game else 0}/{game.red_cards_away if game else 0} Y={game.yellow_cards_home if game else 0}/{game.yellow_cards_away if game else 0}
- Possession: {game.home_possession if game else 'N/A'}

### Recent Trades (last 10)
{json.dumps([{"id": t["trade_id"][:8], "pnl": t["pnl"], "outcome": t["outcome"]} for t in recent_trades], indent=2)}

### Recent Mistakes
{json.dumps([{"pnl": m["pnl"], "weight": m["weight"]} for m in mistakes], indent=2) if mistakes else "None"}
"""

    def _parse_gemini_response(self, text: str) -> Optional[tuple[str, float, float]]:
        try:
            import re
            json_match = re.search(r'```(?:json)?\s*({.*?})\s*```', text, re.DOTALL)
            if json_match:
                text = json_match.group(1)
            result = json.loads(text.strip())
            strategy_map = {
                "A": "mean-reversion", "B": "momentum", "C": "arbitrage",
                "D": "compound", "E": "pass",
                "mean-reversion": "mean-reversion", "momentum": "momentum",
                "arbitrage": "arbitrage", "compound": "compound", "pass": "pass",
            }
            key = result.get("selected_strategy", "E")
            name = strategy_map.get(key, "pass")
            conviction = float(result.get("conviction", 0.3))
            size_mod = float(result.get("size_modifier", 1.0))
            return name, conviction, size_mod
        except Exception as e:
            logger.debug("Failed to parse Gemini response: %s", e)
            return None

    def _fallback_strategy(
        self, prediction: PredictionOutput,
    ) -> tuple[str, float, float]:
        if abs(prediction.inefficiency_score) > 0.4 and prediction.reversion_prob_120s > 0.6:
            return "mean-reversion", prediction.reversion_prob_120s, 1.0
        if abs(prediction.price_delta_next_60s) > 0.02:
            return "momentum", prediction.confidence, 0.8
        if max(prediction.home_prob, prediction.draw_prob, prediction.away_prob) > 0.6:
            return "arbitrage", max(prediction.home_prob, prediction.draw_prob, prediction.away_prob) * prediction.confidence, 0.7
        return "pass", 0.0, 0.0

    def build_trade_signal(
        self,
        prediction: PredictionOutput,
        market: MarketState,
        strategy_name: str,
        conviction: float,
        size_mod: float,
    ) -> Optional[TradeSignal]:
        if strategy_name == "pass" or conviction < 0.3:
            return None

        base_size = min(
            self.config.max_per_trade_usd,
            self.config.initial_capital * 0.1 * conviction * size_mod,
        )

        if strategy_name == "mean-reversion":
            if prediction.reversion_prob_120s > 0.5:
                action = TradeAction.BUY if prediction.inefficiency_score < 0 else TradeAction.SELL
            else:
                return None
            target = market.current_price + (
                -prediction.price_delta_next_60s * 0.5
                if action == TradeAction.BUY
                else prediction.price_delta_next_60s * 0.5
            )
            stop = market.current_price * 0.98 if action == TradeAction.BUY else market.current_price * 1.02

        elif strategy_name == "momentum":
            if abs(prediction.price_delta_next_60s) < 0.01:
                return None
            action = TradeAction.BUY if prediction.price_delta_next_60s > 0 else TradeAction.SELL
            target = market.current_price * (1 + prediction.price_delta_next_60s * 2)
            stop = market.current_price * 0.97

        elif strategy_name in ("arbitrage", "compound"):
            action = TradeAction.BUY
            target = market.current_price * 1.05
            stop = market.current_price * 0.95
        else:
            return None

        return TradeSignal(
            action=action,
            token_id=market.token_id,
            condition_id=market.condition_id,
            size_usd=max(0.5, base_size),
            entry_price=market.current_price,
            target_price=max(0.01, target),
            stop_price=max(0.01, stop),
            conviction=conviction,
            reasoning=f"{strategy_name} (conf:{conviction:.2f}, ineff:{prediction.inefficiency_score:.2f})",
            prediction=prediction,
        )
