from ..core.types import (
    PredictionOutput, TradeSignal, TradeAction, TradeRecord, TradeOutcome,
)


def prediction_to_dict(pred: PredictionOutput) -> dict:
    return {
        "price_delta_next_60s": pred.price_delta_next_60s,
        "reversion_prob_120s": pred.reversion_prob_120s,
        "home_prob": pred.home_prob,
        "draw_prob": pred.draw_prob,
        "away_prob": pred.away_prob,
        "inefficiency_score": pred.inefficiency_score,
        "confidence": pred.confidence,
    }


def signal_to_dict(signal: TradeSignal) -> dict:
    return {
        "action": signal.action.value,
        "token_id": signal.token_id,
        "condition_id": signal.condition_id,
        "size_usd": signal.size_usd,
        "entry_price": signal.entry_price,
        "target_price": signal.target_price,
        "stop_price": signal.stop_price,
        "conviction": signal.conviction,
        "reasoning": signal.reasoning,
        "prediction": prediction_to_dict(signal.prediction),
    }


def dict_to_signal(d: dict) -> TradeSignal:
    return TradeSignal(
        action=TradeAction(d["action"]),
        token_id=d["token_id"],
        condition_id=d.get("condition_id", ""),
        size_usd=d["size_usd"],
        entry_price=d["entry_price"],
        target_price=d["target_price"],
        stop_price=d["stop_price"],
        conviction=d["conviction"],
        reasoning=d["reasoning"],
        prediction=PredictionOutput(**d["prediction"]),
    )


def fball_trade_to_record(fball_trade: dict) -> TradeRecord:
    return TradeRecord(
        trade_id=fball_trade["trade_id"],
        signal=TradeSignal(
            action=TradeAction(fball_trade.get("action", "hold")),
            token_id=fball_trade.get("token_id", ""),
            condition_id=fball_trade.get("condition_id", ""),
            size_usd=float(fball_trade.get("size_usd", 0)),
            entry_price=float(fball_trade.get("entry_price", 0.5)),
            target_price=float(fball_trade.get("target_price", 0.6)),
            stop_price=float(fball_trade.get("stop_price", 0.4)),
            conviction=float(fball_trade.get("conviction", 0.5)),
            reasoning=fball_trade.get("reasoning", ""),
            prediction=PredictionOutput(),
        ),
        entry_time=__import__("datetime").datetime.fromisoformat(fball_trade["entry_time"]),
        exit_time=__import__("datetime").datetime.fromisoformat(fball_trade["exit_time"]) if fball_trade.get("exit_time") else None,
        exit_price=float(fball_trade["exit_price"]) if fball_trade.get("exit_price") else None,
        pnl=float(fball_trade["pnl"]) if fball_trade.get("pnl") else None,
        outcome=TradeOutcome(fball_trade.get("outcome", "open")),
        mistake_weight=float(fball_trade.get("mistake_weight", 0)),
    )
