from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from datetime import datetime


class EngineMode(str, Enum):
    NUMPY = "numpy"
    ONNX = "onnx"
    PYTORCH = "pytorch"
    AUTO = "auto"


class TrainingBackend(str, Enum):
    COLAB = "colab"
    LOCAL = "local"
    PRETRAINED = "pretrained"


class TradeAction(str, Enum):
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"
    PASS = "pass"


class TradeOutcome(str, Enum):
    WON = "won"
    LOST = "lost"
    OPEN = "open"
    CANCELLED = "cancelled"


@dataclass
class MarketState:
    token_id: str
    condition_id: str
    current_price: float
    mid_price: float
    spread: float
    bid_volume: float
    ask_volume: float
    last_trade_price: float
    volume_24h: float
    timestamp: datetime


@dataclass
class GameState:
    fixture_id: int
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    elapsed_minute: int
    home_possession: float
    shots_on_target_home: int
    shots_on_target_away: int
    corners_home: int
    corners_away: int
    red_cards_home: int
    red_cards_away: int
    yellow_cards_home: int
    yellow_cards_away: int
    timestamp: datetime


@dataclass
class FeatureVector:
    prices: list[float]
    price_deltas: list[float]
    volatility: list[float]
    spread: float
    order_imbalance: float
    volume: float
    elapsed_minute: float
    score_diff: int
    cards: int
    possession: float
    shots_ratio: float
    corners_ratio: float
    momentum: float
    reversion_signal: float
    ma_divergences: list[float]
    surprise_index: float


@dataclass
class PredictionOutput:
    price_delta_next_60s: float
    reversion_prob_120s: float
    home_prob: float
    draw_prob: float
    away_prob: float
    inefficiency_score: float
    confidence: float
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class TradeSignal:
    action: TradeAction
    token_id: str
    condition_id: str
    size_usd: float
    entry_price: float
    target_price: float
    stop_price: float
    conviction: float
    reasoning: str
    prediction: PredictionOutput
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class TradeRecord:
    trade_id: str
    signal: TradeSignal
    entry_time: datetime
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    outcome: TradeOutcome = TradeOutcome.OPEN
    mistake_weight: float = 0.0


@dataclass
class ModelConfig:
    input_size: int = 24
    hidden_size: int = 128
    num_layers: int = 2
    sequence_length: int = 60
    dropout: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 32
    num_epochs: int = 10
    mistake_oversample_weight: float = 3.0
    retrain_min_samples: int = 50
    model_version: str = "v1"
