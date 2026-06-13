import numpy as np
from pathlib import Path
from typing import Optional


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15, 15)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


class NumpyLSTM:
    def __init__(self, weights: dict[str, np.ndarray]):
        self.w = weights

    @classmethod
    def from_npy(cls, path: str | Path) -> "NumpyLSTM":
        data = np.load(path, allow_pickle=True).item()
        return cls(data)

    def _lstm_layer(self, x: np.ndarray, w_ih, w_hh, b_ih, b_hh,
                    return_all: bool = False) -> np.ndarray:
        batch, seq_len, inp = x.shape
        hidden = w_hh.shape[1]

        h = np.zeros((batch, hidden), dtype=np.float32)
        c = np.zeros((batch, hidden), dtype=np.float32)

        w_ih_t = w_ih.T.astype(np.float32)
        w_hh_t = w_hh.T.astype(np.float32)
        b_ih_f = b_ih.astype(np.float32)
        b_hh_f = b_hh.astype(np.float32)

        if return_all:
            outputs = np.zeros((seq_len, batch, hidden), dtype=np.float32)

        for t in range(seq_len):
            x_t = x[:, t, :].astype(np.float32)
            gates = x_t @ w_ih_t + b_ih_f + h @ w_hh_t + b_hh_f

            i = _sigmoid(gates[:, :hidden])
            f = _sigmoid(gates[:, hidden:2*hidden])
            g = np.tanh(gates[:, 2*hidden:3*hidden])
            o = _sigmoid(gates[:, 3*hidden:])

            c = f * c + i * g
            h = o * np.tanh(c)

            if return_all:
                outputs[t] = h

        if return_all:
            return outputs.transpose(1, 0, 2)
        return h

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w = self.w
        has_layer2 = "lstm.weight_ih_l1" in w

        if has_layer2:
            l1_out = self._lstm_layer(
                x, w["lstm.weight_ih_l0"], w["lstm.weight_hh_l0"],
                w["lstm.bias_ih_l0"], w["lstm.bias_hh_l0"],
                return_all=True,
            )
            last_h = self._lstm_layer(
                l1_out, w["lstm.weight_ih_l1"], w["lstm.weight_hh_l1"],
                w["lstm.bias_ih_l1"], w["lstm.bias_hh_l1"],
            )
        else:
            last_h = self._lstm_layer(
                x, w["lstm.weight_ih_l0"], w["lstm.weight_hh_l0"],
                w["lstm.bias_ih_l0"], w["lstm.bias_hh_l0"],
            )

        w_pd = w["head_price_delta.weight"].T.astype(np.float32)
        w_rev = w["head_reversion.weight"].T.astype(np.float32)
        w_out = w["head_outcome.weight"].T.astype(np.float32)
        w_ineff = w["head_inefficiency.weight"].T.astype(np.float32)

        price_delta = last_h @ w_pd + w["head_price_delta.bias"].astype(np.float32)
        reversion = _sigmoid(last_h @ w_rev + w["head_reversion.bias"].astype(np.float32))
        outcome = _softmax(last_h @ w_out + w["head_outcome.bias"].astype(np.float32), axis=-1)
        inefficiency = np.tanh(last_h @ w_ineff + w["head_inefficiency.bias"].astype(np.float32))

        return price_delta, reversion, outcome, inefficiency

    def predict(self, x: np.ndarray) -> dict:
        price_delta, reversion, outcome, inefficiency = self.forward(x)
        return {
            "price_delta_next_60s": float(price_delta[0, 0]),
            "reversion_prob_120s": float(reversion[0, 0]),
            "home_prob": float(outcome[0, 0]),
            "draw_prob": float(outcome[0, 1]),
            "away_prob": float(outcome[0, 2]),
            "inefficiency_score": float(inefficiency[0, 0]),
        }
