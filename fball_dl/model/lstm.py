import torch
import torch.nn as nn


class MultiHeadLSTM(nn.Module):
    def __init__(
        self,
        input_size: int = 24,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False,
        )

        self.dropout = nn.Dropout(dropout)

        self.head_price_delta = nn.Linear(hidden_size, 1)
        self.head_reversion = nn.Linear(hidden_size, 1)
        self.head_outcome = nn.Linear(hidden_size, 3)
        self.head_inefficiency = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        last_out = self.dropout(last_out)

        price_delta = self.head_price_delta(last_out)
        reversion = torch.sigmoid(self.head_reversion(last_out))
        outcome = torch.softmax(self.head_outcome(last_out), dim=-1)
        inefficiency = torch.tanh(self.head_inefficiency(last_out))

        return price_delta, reversion, outcome, inefficiency

    def get_weights_dict(self):
        state = self.state_dict()
        return {k: v.cpu().numpy() for k, v in state.items()}

    def load_weights_from_numpy(self, weights_dict: dict[str, "np.ndarray"]):
        import numpy as np
        state = {}
        for k, v in weights_dict.items():
            state[k] = torch.from_numpy(np.array(v))
        self.load_state_dict(state, strict=True)


def create_model(
    input_size: int = 24,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
) -> MultiHeadLSTM:
    return MultiHeadLSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
