"""Static INT8 quantization of the feature extractor."""

import logging
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from lineguard.runtime.preprocess import PreprocessSpec, preprocess


class _Images(CalibrationDataReader):  # type: ignore[misc]
    def __init__(self, images: Sequence[NDArray[np.uint8]], spec: PreprocessSpec) -> None:
        self._batches = iter([{"image": preprocess([i], spec)} for i in images])

    def get_next(self) -> dict[str, NDArray[np.float32]] | None:
        return next(self._batches, None)


def quantize_extractor(
    fp32_path: Path,
    int8_path: Path,
    calibration_images: Sequence[NDArray[np.uint8]],
    spec: PreprocessSpec,
) -> None:
    """Quantize weights per channel and activations per tensor (QDQ format)."""
    root = logging.getLogger()
    level = root.level
    root.setLevel(logging.ERROR)  # the quantizer logs advice through the root logger
    try:
        with tempfile.TemporaryDirectory() as folder:
            prepared = Path(folder) / "prepared.onnx"
            quant_pre_process(str(fp32_path), str(prepared))
            quantize_static(
                str(prepared),
                str(int8_path),
                _Images(calibration_images, spec),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                weight_type=QuantType.QInt8,
                activation_type=QuantType.QInt8,
            )
    finally:
        root.setLevel(level)
