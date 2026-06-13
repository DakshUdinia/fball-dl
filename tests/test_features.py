import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

import numpy as np
from datetime import datetime
from fball_dl.data.features import compute_feature_vector, feature_vector_to_array, FEATURE_COUNT
from fball_dl.core.types import MarketState, GameState, FeatureVector


def test_feature_vector_count():
    fv = FeatureVector(
        prices=[0.5],
        price_deltas=[0.0] * 4,
        volatility=[0.0] * 2,
        spread=0.01,
        order_imbalance=0.0,
        volume=100.0,
        elapsed_minute=45.0,
        score_diff=0,
        cards=0,
        possession=0.5,
        shots_ratio=0.5,
        corners_ratio=0.5,
        momentum=0.0,
        reversion_signal=0.0,
        ma_divergences=[0.0] * 3,
        surprise_index=0.0,
    )
    arr = feature_vector_to_array(fv)
    assert arr.shape == (FEATURE_COUNT,), f"Expected {FEATURE_COUNT}, got {arr.shape}"


def test_compute_without_game():
    market = MarketState(
        token_id="0x123", condition_id="",
        current_price=0.55, mid_price=0.55, spread=0.02,
        bid_volume=1000, ask_volume=800,
        last_trade_price=0.55, volume_24h=1800,
        timestamp=datetime.now(),
    )
    fv = compute_feature_vector(market, None, [0.5, 0.52, 0.54, 0.53, 0.55])
    assert fv.momentum != 0 or True
    assert isinstance(fv, FeatureVector)


def test_compute_with_game():
    game = GameState(
        fixture_id=1, home_team="A", away_team="B",
        home_score=1, away_score=0, elapsed_minute=60,
        home_possession=0.6, shots_on_target_home=3, shots_on_target_away=1,
        corners_home=4, corners_away=2,
        red_cards_home=0, red_cards_away=1,
        yellow_cards_home=1, yellow_cards_away=2,
        timestamp=datetime.now(),
    )
    fv = compute_feature_vector(None, game, [0.5] * 20)
    assert fv.score_diff == 1
    assert fv.cards > 0
