import numpy as np
from typing import Optional

from ..core.types import MarketState, GameState, FeatureVector


FEATURE_COUNT = 24


def compute_feature_vector(
    market: Optional[MarketState],
    game: Optional[GameState],
    price_buffer: list[float],
    prev_feature: Optional[FeatureVector] = None,
) -> FeatureVector:
    prices = price_buffer[-10:] if len(price_buffer) >= 10 else price_buffer

    price_deltas = _compute_deltas(prices)
    volatility = _compute_volatility(prices)
    spread = market.spread if market else 0.0
    order_imbalance = _compute_imbalance(market) if market else 0.0
    volume = market.volume_24h if market else 0.0

    elapsed_minute = game.elapsed_minute if game else 0.0
    score_diff = (game.home_score - game.away_score) if game else 0
    cards = ((game.red_cards_home + game.red_cards_away) * 2 +
             (game.yellow_cards_home + game.yellow_cards_away)) if game else 0
    possession = game.home_possession if game else 0.5
    shots_ratio = _safe_ratio(
        game.shots_on_target_home if game else 0,
        game.shots_on_target_home + game.shots_on_target_away if game else 1,
    )
    corners_ratio = _safe_ratio(
        game.corners_home if game else 0,
        game.corners_home + game.corners_away if game else 1,
    )

    momentum = _compute_momentum(price_buffer)
    reversion_signal = _compute_reversion_signal(price_buffer)

    ma_divergences = _compute_ma_divergences(price_buffer)
    surprise_index = _compute_surprise_index(
        prices, price_deltas, score_diff, elapsed_minute,
    )

    return FeatureVector(
        prices=prices[-5:],
        price_deltas=price_deltas,
        volatility=volatility,
        spread=spread,
        order_imbalance=order_imbalance,
        volume=volume,
        elapsed_minute=elapsed_minute,
        score_diff=score_diff,
        cards=cards,
        possession=possession,
        shots_ratio=shots_ratio,
        corners_ratio=corners_ratio,
        momentum=momentum,
        reversion_signal=reversion_signal,
        ma_divergences=ma_divergences,
        surprise_index=surprise_index,
    )


def feature_vector_to_array(fv: FeatureVector) -> np.ndarray:
    arr = np.zeros(FEATURE_COUNT, dtype=np.float32)
    arr[0] = fv.prices[-1] if fv.prices else 0.5
    arr[1] = fv.price_deltas[0] if len(fv.price_deltas) > 0 else 0.0
    arr[2] = fv.price_deltas[1] if len(fv.price_deltas) > 1 else 0.0
    arr[3] = fv.price_deltas[2] if len(fv.price_deltas) > 2 else 0.0
    arr[4] = fv.volatility[0] if len(fv.volatility) > 0 else 0.0
    arr[5] = fv.volatility[1] if len(fv.volatility) > 1 else 0.0
    arr[6] = fv.spread
    arr[7] = fv.order_imbalance
    arr[8] = fv.volume
    arr[9] = min(fv.elapsed_minute / 90.0, 1.0)
    arr[10] = np.clip(fv.score_diff / 5.0, -1.0, 1.0)
    arr[11] = min(fv.cards / 10.0, 1.0)
    arr[12] = fv.possession
    arr[13] = fv.shots_ratio
    arr[14] = fv.corners_ratio
    arr[15] = fv.momentum
    arr[16] = fv.reversion_signal
    arr[17] = fv.ma_divergences[0] if len(fv.ma_divergences) > 0 else 0.0
    arr[18] = fv.ma_divergences[1] if len(fv.ma_divergences) > 1 else 0.0
    arr[19] = fv.ma_divergences[2] if len(fv.ma_divergences) > 2 else 0.0
    arr[20] = fv.surprise_index
    arr[21] = fv.price_deltas[3] if len(fv.price_deltas) > 3 else 0.0
    arr[22] = fv.volatility[0] if len(fv.volatility) > 0 else 0.0
    arr[23] = fv.spread * 100.0
    return arr


def _compute_deltas(prices: list[float]) -> list[float]:
    if len(prices) < 2:
        return [0.0] * 4
    return [
        prices[-1] - prices[-2],
        prices[-1] - prices[-6] if len(prices) >= 6 else prices[-1] - prices[0],
        prices[-1] - prices[-11] if len(prices) >= 11 else prices[-1] - prices[0],
        prices[-1] - prices[0],
    ]


def _compute_volatility(prices: list[float]) -> list[float]:
    if len(prices) < 5:
        return [0.0, 0.0]
    arr = np.array(prices)
    return [
        float(np.std(arr[-5:])),
        float(np.std(arr)),
    ]


def _compute_imbalance(market: MarketState) -> float:
    total = market.bid_volume + market.ask_volume
    if total == 0:
        return 0.0
    return (market.bid_volume - market.ask_volume) / total


def _safe_ratio(num: int, den: int) -> float:
    if den == 0:
        return 0.5
    return num / den


def _compute_momentum(prices: list[float]) -> float:
    if len(prices) < 10:
        return 0.0
    recent = prices[-5:]
    older = prices[-10:-5]
    if np.mean(older) == 0:
        return 0.0
    return float((np.mean(recent) - np.mean(older)) / np.mean(older))


def _compute_reversion_signal(prices: list[float]) -> float:
    if len(prices) < 20:
        return 0.0
    mean = np.mean(prices)
    current = prices[-1]
    std = np.std(prices)
    if std == 0:
        return 0.0
    z_score = (current - mean) / std
    return float(-np.clip(z_score, -3, 3) / 3.0)


def _compute_ma_divergences(prices: list[float]) -> list[float]:
    if len(prices) < 5:
        return [0.0, 0.0, 0.0]
    current = prices[-1]
    ma5 = np.mean(prices[-5:])
    ma10 = np.mean(prices[-10:]) if len(prices) >= 10 else ma5
    ma20 = np.mean(prices) if len(prices) >= 5 else ma5
    return [
        float(current - ma5),
        float(current - ma10),
        float(current - ma20),
    ]


def _compute_surprise_index(
    prices: list[float],
    deltas: list[float],
    score_diff: int,
    elapsed: float,
) -> float:
    if len(prices) < 5:
        return 0.0
    recent_vol = np.std(prices[-5:])
    if recent_vol == 0:
        return 0.0
    price_jolt = abs(deltas[0]) / (recent_vol + 1e-8)
    time_factor = min(elapsed / 90.0, 1.0)
    score_factor = abs(score_diff)
    return float(price_jolt * (0.5 + time_factor * 0.5) * (1.0 + score_factor * 0.1))
