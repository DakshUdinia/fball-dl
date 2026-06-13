import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

from .types import EngineMode, TrainingBackend

_PROJECT_ROOT = Path(__file__).parent.parent.parent


@dataclass
class Config:
    # Inference engine
    engine_mode: EngineMode = EngineMode.AUTO
    training_backend: TrainingBackend = TrainingBackend.PRETRAINED

    # Polymarket
    polymarket_clob_url: str = "https://clob.polymarket.com"
    polymarket_gamma_url: str = "https://gamma-api.polymarket.com"
    polymarket_ws_url: str = "wss://sports-api.polymarket.com/ws"
    wallet_private_key: str = ""

    # API-Football
    football_api_key: str = ""
    football_league_id: int = 1
    football_season: int = 2026

    # AI
    gemini_api_key: str = ""

    # Telegram
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # Trading
    paper_trading: bool = True
    inference_interval_s: float = 1.5
    max_concurrent_matches: int = 3
    initial_capital: float = 10.0
    max_per_trade_usd: float = 3.0
    daily_max_loss_pct: float = 0.05

    # Model
    model_dir: str = str(_PROJECT_ROOT / "models")
    db_path: str = str(_PROJECT_ROOT / "data" / "fball_dl.db")

    # Self-learning
    mistake_oversample_weight: float = 3.0
    retrain_min_samples: int = 50
    retrain_interval_days: int = 1

    feature_count: int = 24
    sequence_length: int = 60
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 2

    def __post_init__(self):
        Path(self.model_dir).mkdir(parents=True, exist_ok=True)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)


def _safe_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _safe_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


def load_config(env_path: str | None = None) -> Config:
    if env_path is None:
        env_path = _PROJECT_ROOT / ".env"
    if Path(env_path).exists():
        load_dotenv(env_path)

    engine_raw = os.getenv("ENGINE_MODE", "auto").lower()
    engine_map = {
        "auto": EngineMode.AUTO, "numpy": EngineMode.NUMPY,
        "onnx": EngineMode.ONNX, "pytorch": EngineMode.PYTORCH,
    }
    engine_mode = engine_map.get(engine_raw, EngineMode.AUTO)

    train_raw = os.getenv("TRAINING_BACKEND", "pretrained").lower()
    train_map = {
        "colab": TrainingBackend.COLAB, "local": TrainingBackend.LOCAL,
        "pretrained": TrainingBackend.PRETRAINED,
    }
    training_backend = train_map.get(train_raw, TrainingBackend.PRETRAINED)

    return Config(
        engine_mode=engine_mode,
        training_backend=training_backend,
        polymarket_clob_url=os.getenv("POLYMARKET_CLOB_URL", Config.polymarket_clob_url),
        polymarket_gamma_url=os.getenv("POLYMARKET_GAMMA_URL", Config.polymarket_gamma_url),
        polymarket_ws_url=os.getenv("POLYMARKET_WS_URL", Config.polymarket_ws_url),
        wallet_private_key=os.getenv("WALLET_PRIVATE_KEY", ""),
        football_api_key=os.getenv("FOOTBALL_API_KEY", ""),
        football_league_id=_safe_int("FOOTBALL_LEAGUE_ID", 1),
        football_season=_safe_int("FOOTBALL_SEASON", 2026),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=os.getenv("TELEGRAM_CHAT_ID", ""),
        paper_trading=os.getenv("PAPER_TRADING", "true").lower() == "true",
        inference_interval_s=_safe_float("INFERENCE_INTERVAL_S", 1.5),
        max_concurrent_matches=_safe_int("MAX_CONCURRENT_MATCHES", 3),
        initial_capital=_safe_float("INITIAL_CAPITAL", 10.0),
        max_per_trade_usd=_safe_float("RISK_MAX_PER_TRADE_USD", 3.0),
        daily_max_loss_pct=_safe_float("RISK_DAILY_MAX_LOSS_PCT", 0.05),
        model_dir=os.getenv("MODEL_DIR", Config.model_dir),
        db_path=os.getenv("DB_PATH", Config.db_path),
        mistake_oversample_weight=_safe_float("MISTAKE_OVERSAMPLE_WEIGHT", 3.0),
        retrain_min_samples=_safe_int("RETRAIN_MIN_SAMPLES", 50),
        retrain_interval_days=_safe_int("RETRAIN_INTERVAL_DAYS", 1),
    )
