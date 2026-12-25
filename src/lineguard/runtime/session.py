"""ONNX Runtime inference of a model bundle."""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from lineguard.runtime.bundle import EXTRACTOR_FILE, SCORER_FILE, Bundle
from lineguard.runtime.preprocess import PreprocessSpec, preprocess


@dataclass(frozen=True)
class Inference:
    """Raw model output for one part; the threshold is applied by the pipeline."""

    score: float
    anomaly_map: NDArray[np.float32]  # (224, 224)
    extract_ms: float  # preprocessing and backbone
    score_ms: float  # nearest-neighbour search and map


def open_session(path: Path, threads: int = 0) -> ort.InferenceSession:
    """CPU session; ``threads=0`` lets ONNX Runtime decide."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class BundleInspector:
    """Scores part crops with the two graphs of a bundle."""

    def __init__(self, bundle: Bundle, threads: int = 0) -> None:
        self.bundle = bundle
        self._spec = PreprocessSpec()
        self._extractor = open_session(bundle.path / EXTRACTOR_FILE, threads)
        self._scorer = open_session(bundle.path / SCORER_FILE, threads)
        # The first call allocates memory; do it before the line starts.
        self.infer(np.zeros((self._spec.resize, self._spec.resize, 3), np.uint8))

    def infer(self, image: NDArray[np.uint8]) -> Inference:
        start = time.perf_counter()
        batch = preprocess([image], self._spec)
        features = self._extractor.run(None, {"image": batch})[0]
        middle = time.perf_counter()
        score, anomaly_map = self._scorer.run(None, {"features": features})
        end = time.perf_counter()
        return Inference(
            score=float(score[0]),
            anomaly_map=anomaly_map[0],
            extract_ms=(middle - start) * 1e3,
            score_ms=(end - middle) * 1e3,
        )
