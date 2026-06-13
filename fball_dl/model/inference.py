import time
import logging
from typing import Optional

import numpy as np

from ..core.types import PredictionOutput, EngineMode
from ..core.config import Config
from .engine import select_engine, get_inference_func, detect_environment

logger = logging.getLogger("fball-dl.inference")


class InferenceEngine:
    def __init__(self, config: Config):
        self.config = config
        self.engine_mode: EngineMode = EngineMode.NUMPY
        self._infer_func = None
        self._engine_name = "numpy"
        self._setup()

    def _setup(self):
        env = detect_environment()
        self.engine_mode = select_engine(self.config, env)
        self._infer_func, self._engine_name = get_inference_func(
            self.engine_mode, self.config
        )
        logger.info(
            "Inference engine initialized: %s (mode: %s)",
            self._engine_name, self.engine_mode.value,
        )

    def predict(self, features: np.ndarray) -> tuple[PredictionOutput, float]:
        t0 = time.perf_counter()
        result = self._infer_func(features)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return result, elapsed_ms

    def predict_batch(
        self, features_batch: np.ndarray
    ) -> list[tuple[PredictionOutput, float]]:
        results = []
        for features in features_batch:
            if features.ndim == 2:
                features = features[np.newaxis, :, :]
            pred, elapsed = self.predict(features)
            results.append((pred, elapsed))
        return results

    @property
    def engine_name(self) -> str:
        return self._engine_name
