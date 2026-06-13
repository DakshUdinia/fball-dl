import asyncio
import logging
from datetime import datetime
from typing import Optional

import httpx

from ..core.config import Config
from ..core.types import MarketState, GameState

logger = logging.getLogger("fball-dl.data.collector")


class MarketDataCollector:
    def __init__(self, config: Config):
        self.config = config
        self._client = httpx.AsyncClient(timeout=10.0)

    async def fetch_midpoint(self, token_id: str) -> Optional[float]:
        url = f"{self.config.polymarket_clob_url}/midpoint"
        try:
            resp = await self._client.get(url, params={"token_id": token_id})
            resp.raise_for_status()
            data = resp.json()
            return float(data.get("mid", 0.5))
        except Exception as e:
            logger.debug("Failed to fetch midpoint for %s: %s", token_id, e)
            return None

    async def fetch_order_book(self, token_id: str) -> Optional[dict]:
        url = f"{self.config.polymarket_clob_url}/book"
        try:
            resp = await self._client.get(url, params={"token_id": token_id})
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.debug("Failed to fetch order book for %s: %s", token_id, e)
            return None

    async def fetch_market_state(self, token_id: str) -> Optional[MarketState]:
        midpoint = await self.fetch_midpoint(token_id)
        if midpoint is None:
            return None

        book = await self.fetch_order_book(token_id)
        if book is None:
            return MarketState(
                token_id=token_id,
                condition_id="",
                current_price=midpoint,
                mid_price=midpoint,
                spread=0.0,
                bid_volume=0.0,
                ask_volume=0.0,
                last_trade_price=midpoint,
                volume_24h=0.0,
                timestamp=datetime.now(),
            )

        bids = book.get("bids", [])
        asks = book.get("asks", [])
        bid_vol = sum(float(b.get("size", 0)) for b in bids[:10])
        ask_vol = sum(float(a.get("size", 0)) for a in asks[:10])
        best_bid = float(bids[0]["price"]) if bids else midpoint
        best_ask = float(asks[0]["price"]) if asks else midpoint
        spread = best_ask - best_bid

        return MarketState(
            token_id=token_id,
            condition_id="",
            current_price=(best_bid + best_ask) / 2,
            mid_price=midpoint,
            spread=spread,
            bid_volume=bid_vol,
            ask_volume=ask_vol,
            last_trade_price=midpoint,
            volume_24h=bid_vol + ask_vol,
            timestamp=datetime.now(),
        )

    async def fetch_prices_history(
        self, token_id: str, interval: str = "1h", fidelity: int = 1
    ) -> Optional[list[dict]]:
        url = f"{self.config.polymarket_clob_url}/prices-history"
        try:
            resp = await self._client.get(
                url,
                params={
                    "market": token_id,
                    "interval": interval,
                    "fidelity": str(fidelity),
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("history", [])
        except Exception as e:
            logger.warning("Failed to fetch price history: %s", e)
            return None

    async def close(self):
        await self._client.aclose()


class GameDataCollector:
    def __init__(self, config: Config):
        self.config = config
        self._client = httpx.AsyncClient(timeout=10.0)

    async def fetch_live_fixtures(self) -> list[dict]:
        if not self.config.football_api_key:
            logger.warning("No FOOTBALL_API_KEY set")
            return []
        url = "https://v3.football.api-sports.io/fixtures"
        try:
            resp = await self._client.get(
                url,
                params={
                    "live": "all",
                    "league": self.config.football_league_id,
                    "season": self.config.football_season,
                },
                headers={"x-apisports-key": self.config.football_api_key},
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", [])
        except Exception as e:
            logger.warning("Failed to fetch live fixtures: %s", e)
            return []

    def parse_game_state(self, fixture: dict) -> Optional[GameState]:
        try:
            f = fixture.get("fixture", {})
            g = fixture.get("goals", {})
            s = fixture.get("score", {})
            teams = fixture.get("teams", {})
            stats = fixture.get("statistics", [{}])
            if stats and len(stats) > 0:
                stats = stats[0]

            home_team = teams.get("home", {}).get("name", "Home")
            away_team = teams.get("away", {}).get("name", "Away")
            home_score = int(g.get("home", 0) or 0)
            away_score = int(g.get("away", 0) or 0)
            elapsed = int(f.get("status", {}).get("elapsed", 0) or 0)

            return GameState(
                fixture_id=int(f.get("id", 0)),
                home_team=home_team,
                away_team=away_team,
                home_score=home_score,
                away_score=away_score,
                elapsed_minute=elapsed,
                home_possession=0.5,
                shots_on_target_home=0,
                shots_on_target_away=0,
                corners_home=0,
                corners_away=0,
                red_cards_home=0,
                red_cards_away=0,
                yellow_cards_home=0,
                yellow_cards_away=0,
                timestamp=datetime.now(),
            )
        except Exception as e:
            logger.debug("Failed to parse game state: %s", e)
            return None

    async def close(self):
        await self._client.aclose()
