"""Send dataset images down the simulated belt and collect what the camera station sees."""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.typing import NDArray

from lineguard.config import LineConfig, SimulatorConfig
from lineguard.data import Sample, load_image
from lineguard.detection import ClassicalDetector
from lineguard.simulator import ConveyorSimulator, PartSample
from lineguard.tracking import CropStation

_CHUNK = 40  # images per simulated run


class _ListProvider:
    """Carrier ``k`` holds the ``k``-th sample; carriers after the last repeat it."""

    def __init__(self, samples: Sequence[Sample], size: int) -> None:
        self._samples = samples
        self._size = size

    def _sample(self, part_id: int) -> Sample:
        return self._samples[min(part_id, len(self._samples) - 1)]

    def defect_type_of(self, part_id: int) -> str:
        return self._sample(part_id).defect_type

    def get(self, part_id: int) -> PartSample:
        sample = self._sample(part_id)
        image = load_image(sample.image_path, size=self._size)
        mask = np.zeros((self._size, self._size), np.uint8)
        return PartSample(image, mask, sample.defect_type, str(sample.image_path))


def _capture_chunk(
    samples: Sequence[Sample], simulator: SimulatorConfig, seed: int
) -> list[NDArray[np.uint8]]:
    vision = LineConfig().vision
    belt = simulator.belt
    travel = vision.trigger_x_px + belt.carrier_size_px / 2 + (len(samples) - 1) * belt.pitch_px
    config = simulator.model_copy(
        update={"seed": seed, "duration_s": travel / belt.speed_px_s + 0.3}
    )
    provider = _ListProvider(samples, belt.carrier_size_px - 2 * belt.carrier_frame_px)
    station = CropStation(vision, ClassicalDetector(vision.detector))
    crops = {
        crop.part_id: crop.image
        for frame in ConveyorSimulator(config, provider)
        for crop in station.process(frame.image, frame.t_s)
    }
    if sorted(crops) != list(range(len(samples))):
        raise RuntimeError(f"belt run lost parts: got {len(crops)} crops for {len(samples)}")
    return [crops[k] for k in range(len(samples))]


def capture_crops(
    samples: Sequence[Sample],
    simulator: SimulatorConfig | None = None,
    seed: int = 0,
    workers: int = 4,
) -> list[NDArray[np.uint8]]:
    """One 256 x 256 crop per sample, in order, through simulator, tracker and cropper."""
    simulator = simulator or LineConfig().simulator
    chunks = [samples[i : i + _CHUNK] for i in range(0, len(samples), _CHUNK)]
    if len(chunks) <= 1:
        return [crop for chunk in chunks for crop in _capture_chunk(chunk, simulator, seed)]
    with ProcessPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
        futures = [
            pool.submit(_capture_chunk, chunk, simulator, seed + k)
            for k, chunk in enumerate(chunks)
        ]
        return [crop for future in futures for crop in future.result()]
