"""PyTorch to ONNX export of the extractor and the scorer."""

import warnings
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from lineguard.anomaly.extractor import PatchExtractor
from lineguard.anomaly.scorer import Scorer

OPSET = 20


def _export(module: nn.Module, example: torch.Tensor, path: Path, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            module.cpu().eval(),
            (example,),
            path,
            input_names=names[:1],
            output_names=names[1:],
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
            verbose=False,
        )


def export_extractor(extractor: PatchExtractor, path: Path, input_size: int = 224) -> None:
    """Fixed input shape: one part at a time, ``(1, 3, input_size, input_size)``."""
    example = torch.zeros(1, 3, input_size, input_size)
    _export(extractor, example, path, ["image", "features"])


def export_scorer(bank: NDArray[np.float32], path: Path, input_size: int = 224) -> None:
    """The memory bank becomes an initializer of the graph."""
    example = torch.zeros(1, (input_size // 8) ** 2, bank.shape[1])
    _export(Scorer(bank, input_size), example, path, ["features", "score", "map"])
