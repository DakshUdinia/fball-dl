import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

import numpy as np
from fball_dl.model.numpy_lstm import NumpyLSTM


def test_numpy_lstm_forward_pass():
    h = 128
    inp = 24
    w = {
        "lstm.weight_ih_l0": np.random.randn(4 * h, inp).astype(np.float32) * 0.01,
        "lstm.weight_hh_l0": np.random.randn(4 * h, h).astype(np.float32) * 0.01,
        "lstm.bias_ih_l0": np.zeros((4 * h,), dtype=np.float32),
        "lstm.bias_hh_l0": np.zeros((4 * h,), dtype=np.float32),
        "lstm.weight_ih_l1": np.random.randn(4 * h, h).astype(np.float32) * 0.01,
        "lstm.weight_hh_l1": np.random.randn(4 * h, h).astype(np.float32) * 0.01,
        "lstm.bias_ih_l1": np.zeros((4 * h,), dtype=np.float32),
        "lstm.bias_hh_l1": np.zeros((4 * h,), dtype=np.float32),
        "head_price_delta.weight": np.random.randn(1, h).astype(np.float32) * 0.01,
        "head_price_delta.bias": np.zeros((1,), dtype=np.float32),
        "head_reversion.weight": np.random.randn(1, h).astype(np.float32) * 0.01,
        "head_reversion.bias": np.zeros((1,), dtype=np.float32),
        "head_outcome.weight": np.random.randn(3, h).astype(np.float32) * 0.01,
        "head_outcome.bias": np.zeros((3,), dtype=np.float32),
        "head_inefficiency.weight": np.random.randn(1, h).astype(np.float32) * 0.01,
        "head_inefficiency.bias": np.zeros((1,), dtype=np.float32),
    }

    model = NumpyLSTM(w)

    x = np.random.randn(1, 60, 24).astype(np.float32)
    result = model.predict(x)

    assert "price_delta_next_60s" in result
    assert "reversion_prob_120s" in result
    assert "home_prob" in result
    assert "draw_prob" in result
    assert "away_prob" in result
    assert "inefficiency_score" in result

    probs = [result["home_prob"], result["draw_prob"], result["away_prob"]]
    assert abs(sum(probs) - 1.0) < 0.01, f"Probs should sum to 1, got {sum(probs)}"
    assert 0 <= result["reversion_prob_120s"] <= 1
    assert -1 <= result["inefficiency_score"] <= 1


def test_numpy_lstm_batch():
    h = 128
    inp = 24
    w = {
        "lstm.weight_ih_l0": np.random.randn(4 * h, inp).astype(np.float32) * 0.01,
        "lstm.weight_hh_l0": np.random.randn(4 * h, h).astype(np.float32) * 0.01,
        "lstm.bias_ih_l0": np.zeros((4 * h,), dtype=np.float32),
        "lstm.bias_hh_l0": np.zeros((4 * h,), dtype=np.float32),
        "lstm.weight_ih_l1": np.random.randn(4 * h, h).astype(np.float32) * 0.01,
        "lstm.weight_hh_l1": np.random.randn(4 * h, h).astype(np.float32) * 0.01,
        "lstm.bias_ih_l1": np.zeros((4 * h,), dtype=np.float32),
        "lstm.bias_hh_l1": np.zeros((4 * h,), dtype=np.float32),
        "head_price_delta.weight": np.random.randn(1, h).astype(np.float32) * 0.01,
        "head_price_delta.bias": np.zeros((1,), dtype=np.float32),
        "head_reversion.weight": np.random.randn(1, h).astype(np.float32) * 0.01,
        "head_reversion.bias": np.zeros((1,), dtype=np.float32),
        "head_outcome.weight": np.random.randn(3, h).astype(np.float32) * 0.01,
        "head_outcome.bias": np.zeros((3,), dtype=np.float32),
        "head_inefficiency.weight": np.random.randn(1, h).astype(np.float32) * 0.01,
        "head_inefficiency.bias": np.zeros((1,), dtype=np.float32),
    }

    model = NumpyLSTM(w)
    x = np.random.randn(4, 60, 24).astype(np.float32)
    pd, rev, out, ineff = model.forward(x)

    assert pd.shape == (4, 1)
    assert rev.shape == (4, 1)
    assert out.shape == (4, 3)
    assert ineff.shape == (4, 1)
