"""Training of the carrier detector on simulated scenes, and its export to ONNX."""

import hashlib
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from lineguard.anomaly.extractor import pick_device
from lineguard.config import DetectorConfig
from lineguard.detection.centernet import STRIDE, CenterNet, detection_loss, encode
from lineguard.detection.dataset import SceneConfig, scenes
from lineguard.detection.learned import (
    MEAN,
    MODEL_FILE,
    STD,
    DetectorMeta,
    LearnedDetector,
    prepare,
    write_detector,
)
from lineguard.reporting import library_versions, markdown_table, write_report

logger = logging.getLogger(__name__)
_OPSET = 20
_VALIDATION_START = 1_000_000  # scene numbers never used for training
_CHECK_START = 2_000_000
_CHECK_FRAMES = 20
_MAX_DIFFERENCE = 1e-3


@dataclass(frozen=True)
class TrainConfig:
    out: Path
    seed: int = 0
    train_scenes: int = 1600
    validation_scenes: int = 200
    epochs: int = 8
    batch_size: int = 16
    learning_rate: float = 5e-4
    width: int = 320
    height: int = 180
    device: str = "auto"
    pretrained: bool = True
    workers: int = 4

    @property
    def command(self) -> str:
        return (
            f"lineguard detector-train --out {self.out} --scenes {self.train_scenes} "
            f"--epochs {self.epochs} --input {self.width}x{self.height} --seed {self.seed}"
        )


Encoded = tuple[NDArray[np.uint8], dict[str, NDArray[np.float32]]]


def _render(seed: int, start: int, count: int, width: int, height: int) -> list[Encoded]:
    cv2.setNumThreads(1)
    items = []
    for scene in scenes(seed, count, SceneConfig(), start):
        scale = np.array([width / scene.image.shape[1], height / scene.image.shape[0]] * 2)
        small = cv2.resize(scene.image, (width, height), interpolation=cv2.INTER_AREA)
        target = encode(
            (scene.boxes * scale).astype(np.float32),
            (scene.partial * scale).astype(np.float32),
            width,
            height,
        )
        items.append((cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.uint8), target))
    return items


def _load(config: TrainConfig, start: int, count: int) -> list[Encoded]:
    """Render scenes in worker processes. The result does not depend on their number."""
    if config.workers <= 1:
        return _render(config.seed, start, count, config.width, config.height)
    step = 64
    with ProcessPoolExecutor(max_workers=config.workers) as pool:
        jobs = [
            pool.submit(
                _render, config.seed, start + k, min(step, count - k), config.width, config.height
            )
            for k in range(0, count, step)
        ]
        return [item for job in jobs for item in job.result()]


def _batch(items: list[Encoded], device: str) -> tuple[torch.Tensor, dict[str, Any]]:
    images = np.stack([image for image, _ in items]).astype(np.float32)
    batch = torch.from_numpy(((images - MEAN) / STD).transpose(0, 3, 1, 2).copy()).to(device)
    keys = items[0][1].keys()
    target = {k: torch.from_numpy(np.stack([t[k] for _, t in items])).to(device) for k in keys}
    return batch, target


def _validate(model: CenterNet, items: list[Encoded], size: int, device: str) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for k in range(0, len(items), size):
            images, target = _batch(items[k : k + size], device)
            loss = detection_loss(model(images), target)["total"]
            total += loss.item() * len(items[k : k + size])
    return total / len(items)


def export_detector(model: CenterNet, path: Path, width: int, height: int) -> None:
    """Fixed input size; outputs are the raw maps, decoding stays in NumPy."""
    model = model.cpu().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        program = torch.onnx.export(
            model,
            (torch.zeros(1, 3, height, width),),
            input_names=["image"],
            output_names=["heatmap", "size", "offset"],
            opset_version=_OPSET,
            dynamo=True,
            verbose=False,
        )
    assert program is not None
    program.save(str(path), external_data=False)


def _export_check(model: CenterNet, folder: Path, config: TrainConfig) -> dict[str, float]:
    """Largest heatmap difference between PyTorch and the exported graph on seeded scenes."""
    detector = LearnedDetector(DetectorConfig(kind="learned", model=folder))
    worst = 0.0
    for scene in scenes(config.seed, _CHECK_FRAMES, SceneConfig(), _CHECK_START):
        batch = torch.from_numpy(prepare(scene.image, config.width, config.height))
        with torch.no_grad():
            expected = model(batch)[0].numpy()
        worst = max(worst, float(np.abs(detector.heatmaps(scene.image)[0] - expected).max()))
    if worst > _MAX_DIFFERENCE:
        raise RuntimeError(f"the exported detector differs from PyTorch by {worst:.2e}")
    return {"frames": _CHECK_FRAMES, "heatmap_max_difference": worst}


def train_detector(config: TrainConfig) -> tuple[CenterNet, DetectorMeta]:
    """Train, export and write the detector folder. The best validation epoch is kept."""
    device = pick_device(config.device)
    with torch.random.fork_rng():  # seeds the new layers without touching global state
        torch.manual_seed(config.seed)
        model = CenterNet(pretrained=config.pretrained).to(device)
    train = _load(config, 0, config.train_scenes)
    validation = _load(config, _VALIDATION_START, config.validation_scenes)
    steps = config.epochs * -(-len(train) // config.batch_size)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=config.learning_rate, total_steps=steps
    )
    rng = np.random.default_rng([config.seed, 21])
    history: list[dict[str, float]] = []
    best, best_state = float("inf"), None
    for epoch in range(config.epochs):
        model.train()
        running = 0.0
        order = rng.permutation(len(train))
        for k in range(0, len(order), config.batch_size):
            images, target = _batch([train[i] for i in order[k : k + config.batch_size]], device)
            loss = detection_loss(model(images), target)["total"]
            optimiser.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimiser.step()
            schedule.step()
            running += loss.item() * len(images)
        validation_loss = _validate(model, validation, config.batch_size, device)
        history.append(
            {"epoch": epoch + 1, "train": running / len(train), "validation": validation_loss}
        )
        logger.info(
            "epoch %d of %d: training loss %.3f, validation loss %.3f",
            *(epoch + 1, config.epochs, running / len(train), validation_loss),
        )
        if validation_loss < best:
            best = validation_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    config.out.mkdir(parents=True, exist_ok=True)
    model_path = config.out / MODEL_FILE
    export_detector(model, model_path, config.width, config.height)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()}
    meta = DetectorMeta(
        input_width=config.width,
        input_height=config.height,
        stride=STRIDE,
        model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        training={
            "command": config.command,
            "config": settings | {"device": device},
            "history": history,
            "versions": library_versions(),
        },
    )
    write_detector(config.out, meta)
    check = _export_check(model, config.out, config)
    meta = meta.model_copy(update={"training": meta.training | {"export_check": check}})
    write_detector(config.out, meta)
    return model, meta


def write_training_report(config: TrainConfig, meta: DetectorMeta, out_dir: Path) -> Path:
    history = meta.training["history"]
    device = meta.training["config"]["device"]
    best = min(history, key=lambda r: r["validation"])
    check = meta.training["export_check"]
    rows = [[int(r["epoch"]), r["train"], r["validation"]] for r in history]
    return write_report(
        out_dir,
        f"detector_training_{config.width}x{config.height}",
        title=f"Training of the carrier detector, input {config.width} x {config.height}",
        data_source="synthetic",
        command=config.command,
        seed=config.seed,
        results=meta.training | {"model_sha256": meta.model_sha256},
        body=f"""
CenterNet-style network on a ResNet-18 backbone with ImageNet weights, input
{config.width} x {config.height}, output stride {STRIDE}. Trained on {config.train_scenes}
simulated scenes with random belt, lane, lighting, blur, noise and foreign objects;
{config.validation_scenes} other scenes for validation. Device: {device}, {config.epochs}
epochs. The weights of epoch {int(best["epoch"])} (validation loss {best["validation"]:.3f})
were exported.

Runs on the same device reproduce the data exactly; the weights can differ slightly,
because GPU kernels are not bit-exact.

The ONNX graph was compared with PyTorch on {check["frames"]} other scenes: the heatmaps
differ by at most {check["heatmap_max_difference"]:.1e} (limit {_MAX_DIFFERENCE:.0e}).

{markdown_table(["epoch", "training loss", "validation loss"], rows)}
""",
    )
