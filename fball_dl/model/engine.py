import os
import importlib.util
import logging
from pathlib import Path
from typing import Callable, Optional

from ..core.types import EngineMode, PredictionOutput
from ..core.config import Config

logger = logging.getLogger("fball-dl.engine")


def _is_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def detect_environment() -> dict:
    return {
        "pytorch": _is_package("torch"),
        "onnxruntime": _is_package("onnxruntime"),
        "numpy": _is_package("numpy"),
        "colab": "COLAB_GPU" in os.environ,
        "gpu": (_is_package("torch") and
                __import__("torch").cuda.is_available()) if _is_package("torch") else False,
    }


def select_engine(config: Config, env: dict | None = None) -> EngineMode:
    if env is None:
        env = detect_environment()

    if config.engine_mode != EngineMode.AUTO:
        chosen = config.engine_mode
        if chosen == EngineMode.PYTORCH and not env["pytorch"]:
            logger.warning("PyTorch requested but not installed, falling back")
        elif chosen == EngineMode.ONNX and not env["onnxruntime"]:
            logger.warning("ONNX requested but not installed, falling back")
        else:
            return chosen

    if env["onnxruntime"]:
        logger.info("Selected engine: ONNX Runtime (fastest available)")
        return EngineMode.ONNX
    if env["pytorch"]:
        logger.info("Selected engine: PyTorch")
        return EngineMode.PYTORCH

    logger.info("Selected engine: NumPy forward pass (lightweight)")
    return EngineMode.NUMPY


def get_inference_func(
    engine: EngineMode,
    config: Config,
) -> tuple[Callable, str]:
    model_path = _resolve_model_path(engine, config)

    if engine == EngineMode.PYTORCH:
        return _make_pytorch_inference(model_path), "pytorch"
    elif engine == EngineMode.ONNX:
        return _make_onnx_inference(model_path), "onnx"
    else:
        return _make_numpy_inference(model_path), "numpy"


def _resolve_model_path(engine: EngineMode, config: Config) -> str:
    model_dir = Path(config.model_dir)
    candidates = {
        EngineMode.PYTORCH: [
            model_dir / "lstm_latest.pt",
            model_dir / "lstm_v1.pt",
        ],
        EngineMode.ONNX: [
            model_dir / "lstm_latest.onnx",
            model_dir / "lstm_v1.onnx",
        ],
        EngineMode.NUMPY: [
            model_dir / "weights.npy",
        ],
    }
    for path in candidates.get(engine, []):
        if path.exists():
            return str(path)
    fallback = model_dir / "weights.npy"
    if not fallback.exists():
        _generate_dummy_weights(str(fallback), config)
    return str(fallback)


def _generate_dummy_weights(path: str, config: Config):
    import numpy as np
    logger.info("No pretrained weights found. Generating dummy weights for initial inference...")
    h = config.lstm_hidden_size
    inp = config.feature_count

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
    np.save(path, w)
    Path(path + ".placeholder").touch()
    logger.info("Dummy weights saved to %s", path)


def _make_numpy_inference(model_path: str):
    from .numpy_lstm import NumpyLSTM
    model = NumpyLSTM.from_npy(model_path)

    def infer(features: "np.ndarray") -> PredictionOutput:
        import numpy as np
        if features.ndim == 2:
            features = features[np.newaxis, :, :]
        result = model.predict(features)
        return PredictionOutput(
            price_delta_next_60s=result["price_delta_next_60s"],
            reversion_prob_120s=result["reversion_prob_120s"],
            home_prob=result["home_prob"],
            draw_prob=result["draw_prob"],
            away_prob=result["away_prob"],
            inefficiency_score=result["inefficiency_score"],
            confidence=1.0 - abs(result["inefficiency_score"]),
        )

    return infer


def _make_pytorch_inference(model_path: str):
    import torch
    from .lstm import MultiHeadLSTM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiHeadLSTM()
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    @torch.no_grad()
    def infer(features: "np.ndarray") -> PredictionOutput:
        import numpy as np
        if features.ndim == 2:
            features = features[np.newaxis, :, :]
        tensor = torch.from_numpy(features.astype(np.float32)).to(device)
        price_delta, reversion, outcome, inefficiency = model(tensor)
        return PredictionOutput(
            price_delta_next_60s=float(price_delta[0, 0]),
            reversion_prob_120s=float(reversion[0, 0]),
            home_prob=float(outcome[0, 0]),
            draw_prob=float(outcome[0, 1]),
            away_prob=float(outcome[0, 2]),
            inefficiency_score=float(inefficiency[0, 0]),
            confidence=1.0 - abs(float(inefficiency[0, 0])),
        )

    return infer


def _make_onnx_inference(model_path: str):
    import onnxruntime as ort

    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name

    def infer(features: "np.ndarray") -> PredictionOutput:
        import numpy as np
        if features.ndim == 2:
            features = features[np.newaxis, :, :]
        inputs = {input_name: features.astype(np.float32)}
        outputs = session.run(None, inputs)
        price_delta, reversion, outcome, inefficiency = outputs
        return PredictionOutput(
            price_delta_next_60s=float(price_delta[0, 0]),
            reversion_prob_120s=float(reversion[0, 0]),
            home_prob=float(outcome[0, 0]),
            draw_prob=float(outcome[0, 1]),
            away_prob=float(outcome[0, 2]),
            inefficiency_score=float(inefficiency[0, 0]),
            confidence=1.0 - abs(float(inefficiency[0, 0])),
        )

    return infer
