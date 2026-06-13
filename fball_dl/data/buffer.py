import numpy as np
from collections import deque
from typing import Optional

from ..core.types import FeatureVector, MarketState, GameState
from .features import compute_feature_vector, feature_vector_to_array, FEATURE_COUNT


class FeatureBuffer:
    def __init__(self, sequence_length: int = 60, feature_count: int = FEATURE_COUNT):
        self.sequence_length = sequence_length
        self.feature_count = feature_count
        self.prices: deque[float] = deque(maxlen=120)
        self.features: deque[np.ndarray] = deque(maxlen=sequence_length)
        self._latest_market: Optional[MarketState] = None
        self._latest_game: Optional[GameState] = None
        self._latest_feature_vector: Optional[FeatureVector] = None

    def update(
        self,
        market: Optional[MarketState] = None,
        game: Optional[GameState] = None,
    ):
        if market:
            self._latest_market = market
            self.prices.append(market.mid_price)

        if game:
            self._latest_game = game

        if market or game:
            fv = compute_feature_vector(
                self._latest_market,
                self._latest_game,
                list(self.prices),
                self._latest_feature_vector,
            )
            self._latest_feature_vector = fv
            arr = feature_vector_to_array(fv)
            self.features.append(arr)

    def get_sequence(self) -> np.ndarray:
        if len(self.features) == 0:
            return np.zeros((self.sequence_length, self.feature_count), dtype=np.float32)

        if len(self.features) >= self.sequence_length:
            return np.array(list(self.features)[-self.sequence_length:], dtype=np.float32)

        pad_len = self.sequence_length - len(self.features)
        existing = np.array(list(self.features), dtype=np.float32)
        padding = np.repeat(existing[[0]], pad_len, axis=0)
        return np.vstack([padding, existing])

    def __len__(self) -> int:
        return len(self.features)

    @property
    def latest_price(self) -> float:
        return self.prices[-1] if self.prices else 0.5

    def reset(self):
        self.prices.clear()
        self.features.clear()
        self._latest_market = None
        self._latest_game = None
        self._latest_feature_vector = None
