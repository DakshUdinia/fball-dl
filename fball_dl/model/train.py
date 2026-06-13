import logging
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.config import Config
from ..core.database import Database
from .export import export_pytorch_to_numpy

logger = logging.getLogger("fball-dl.train")


def prepare_training_data(
    db: Database,
    config: Config,
) -> tuple[np.ndarray, dict]:
    mistakes = db.get_mistake_buffer(limit=200)
    trades = db.get_recent_trades(limit=200)

    features_list = []
    targets = {
        "price_delta": [],
        "reversion": [],
        "outcome": [],
        "inefficiency": [],
    }

    for m in mistakes:
        import json
        try:
            feat = json.loads(m["features_json"])
            pred = json.loads(m["prediction_json"])
        except (json.JSONDecodeError, TypeError):
            continue

        vec = _dict_to_feature_vector(feat, config)
        features_list.append(vec)

        actual_outcome = m["actual_outcome"]
        pnl = m["pnl"]

        weight = float(m.get("weight", config.mistake_oversample_weight))
        for _ in range(int(weight)):
            features_list.append(vec)
            targets["price_delta"].append(pnl * 0.1)
            targets["reversion"].append(1.0 if pnl < 0 else 0.0)
            targets["outcome"].append([1, 0, 0] if actual_outcome == "home" else
                                      [0, 1, 0] if actual_outcome == "draw" else
                                      [0, 0, 1])
            targets["inefficiency"].append(np.clip(pnl * 0.2, -1, 1))

    for t in trades:
        if t.get("pnl") is None:
            continue
        feat = _trade_to_features(t, config)
        if feat is None:
            continue
        features_list.append(feat)

        pnl = t["pnl"]
        targets["price_delta"].append(pnl * 0.1)
        targets["reversion"].append(1.0 if pnl < 0 else 0.0)
        targets["outcome"].append([1, 0, 0])
        targets["inefficiency"].append(np.clip(pnl * 0.2, -1, 1))

    if not features_list:
        return np.zeros((0, config.sequence_length, config.feature_count)), targets

    X = np.stack(features_list, axis=0)
    for k in targets:
        targets[k] = np.array(targets[k], dtype=np.float32)

    return X, targets


def _dict_to_feature_vector(d: dict, config: Config) -> np.ndarray:
    arr = np.zeros((config.sequence_length, config.feature_count), dtype=np.float32)
    for i in range(min(config.sequence_length, len(d.get("prices", [])))):
        arr[i] = _compute_features(d, i)
    return arr


def _compute_features(d: dict, i: int) -> np.ndarray:
    vec = np.zeros(24, dtype=np.float32)
    prices = d.get("prices", [])
    if i < len(prices):
        vec[0] = prices[i]
        vec[1] = prices[i] - prices[max(0, i - 1)]
        vec[2] = prices[i] - prices[max(0, i - 5)]
        vec[3] = prices[i] - prices[max(0, i - 10)]
    vec[4] = d.get("spread", 0)
    vec[5] = d.get("volume", 0)
    vec[6] = d.get("elapsed_minute", 0) / 90.0
    vec[7] = d.get("score_diff", 0)
    vec[8] = d.get("cards", 0) / 5.0
    vec[9] = d.get("possession", 0.5)
    vec[10] = d.get("momentum", 0)
    vec[11] = d.get("reversion_signal", 0)
    return vec


def _trade_to_features(t: dict, config: Config) -> Optional[np.ndarray]:
    import json
    try:
        pred = json.loads(t.get("prediction_json", "{}"))
    except (json.JSONDecodeError, TypeError):
        return None
    vec = np.zeros((config.sequence_length, config.feature_count), dtype=np.float32)
    for i in range(config.sequence_length):
        vec[i, 0] = t.get("entry_price", 0.5)
        vec[i, 4] = pred.get("inefficiency_score", 0)
        vec[i, 11] = pred.get("reversion_prob_120s", 0)
    return vec


def fine_tune(
    db: Database,
    config: Config,
    model_version: str = "v1",
) -> Optional[str]:
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from .lstm import MultiHeadLSTM, create_model
    except ImportError:
        logger.warning("PyTorch not available. Cannot fine-tune locally.")
        return None

    X, targets = prepare_training_data(db, config)
    if len(X) == 0:
        logger.info("No training data available. Skipping fine-tune.")
        return None

    model = create_model(
        input_size=config.feature_count,
        hidden_size=config.lstm_hidden_size,
        num_layers=config.lstm_num_layers,
    )
    model_path = Path(config.model_dir) / f"lstm_{model_version}.pt"
    if model_path.exists():
        state = torch.load(str(model_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    mse = nn.MSELoss()
    bce = nn.BCELoss()
    ce = nn.CrossEntropyLoss()

    dataset_size = len(X)
    batch_size = min(config.batch_size, dataset_size)
    epochs = config.num_epochs

    model.train()
    for epoch in range(epochs):
        perm = np.random.permutation(dataset_size)
        epoch_loss = 0.0
        for start in range(0, dataset_size, batch_size):
            idx = perm[start:start + batch_size]
            batch_X = torch.from_numpy(X[idx])
            batch_pd = torch.from_numpy(targets["price_delta"][idx])
            batch_rev = torch.from_numpy(targets["reversion"][idx])
            batch_out = torch.from_numpy(targets["outcome"][idx])
            batch_ineff = torch.from_numpy(targets["inefficiency"][idx])

            optimizer.zero_grad()
            pd_pred, rev_pred, out_pred, ineff_pred = model(batch_X)

            pd_pred = pd_pred.squeeze()
            rev_pred = rev_pred.squeeze()
            ineff_pred = ineff_pred.squeeze()

            loss = (
                mse(pd_pred, batch_pd) * 0.3 +
                bce(rev_pred, batch_rev) * 0.3 +
                ce(out_pred, batch_out.argmax(dim=1)) * 0.2 +
                mse(ineff_pred, batch_ineff) * 0.2
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        logger.info("Epoch %d/%d, loss: %.4f", epoch + 1, epochs, epoch_loss)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(model_path))
    export_pytorch_to_numpy(model, config.model_dir, version=model_version)

    db.register_model(
        version=model_version,
        path=str(model_path),
        engine_type="pytorch",
        score=1.0 / (epoch_loss + 1e-8),
        trades_trained_on=dataset_size,
    )
    db.activate_model(model_version)

    logger.info("Fine-tune complete. Model saved: %s", model_path)
    return str(model_path)
