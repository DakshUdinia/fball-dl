import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

import numpy as np
from fball_dl.model.inference import InferenceEngine
from fball_dl.core.config import Config
from fball_dl.core.types import EngineMode


def test_inference_engine_numpy():
    config = Config(engine_mode=EngineMode.NUMPY)
    engine = InferenceEngine(config)
    assert engine.engine_name == "numpy"

    features = np.random.randn(1, 60, 24).astype(np.float32)
    pred, elapsed = engine.predict(features)

    assert pred is not None
    assert 0 <= pred.reversion_prob_120s <= 1
    assert -1 <= pred.inefficiency_score <= 1
    assert elapsed > 0
    print(f"Inference took: {elapsed:.3f}ms")


def test_inference_speed():
    config = Config(engine_mode=EngineMode.NUMPY)
    engine = InferenceEngine(config)

    features = np.random.randn(1, 60, 24).astype(np.float32)

    engine.predict(features)

    times = []
    for _ in range(20):
        _, elapsed = engine.predict(features)
        times.append(elapsed)

    avg_ms = np.mean(times)
    print(f"Average inference over 20 runs (after warmup): {avg_ms:.3f}ms")
    assert avg_ms < 200, f"Inference too slow: {avg_ms:.1f}ms"
