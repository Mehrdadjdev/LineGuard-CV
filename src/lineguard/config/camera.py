"""The same line seen by a camera with more or fewer pixels."""

from lineguard.config.schema import LineConfig


def _whole(value: float, name: str) -> int:
    if not value.is_integer():
        raise ValueError(
            f"{name} would be {value:g} pixels; choose a scale that gives whole pixels"
        )
    return int(value)


def scale_camera(config: LineConfig, scale: float) -> LineConfig:
    """Replace the camera by one with ``scale`` times the pixels per millimetre.

    Field of view, belt and timing stay as they are, so every length in pixels grows,
    including the blur of a badly focused lens. Sensor noise is per pixel and stays.
    """
    if scale <= 0:
        raise ValueError(f"the camera scale must be positive, got {scale}")
    simulator, vision = config.simulator, config.vision
    camera, belt, drift = simulator.camera, simulator.belt, simulator.drift
    whole = {
        name: _whole(getattr(model, name) * scale, name)
        for model, names in (
            (camera, ("width", "height")),
            (belt, ("carrier_size_px", "carrier_frame_px")),
            (vision.crop, ("size_px",)),
        )
        for name in names
    }
    # Built from dictionaries, because model_copy would skip the validation.
    changes = {
        "simulator": simulator.model_dump()
        | {
            "camera": camera.model_dump()
            | {name: whole[name] for name in ("width", "height")}
            | {"jitter_px": camera.jitter_px * scale},
            "belt": belt.model_dump()
            | {name: whole[name] for name in ("carrier_size_px", "carrier_frame_px")}
            | {
                name: getattr(belt, name) * scale
                for name in ("speed_px_s", "pitch_px", "lane_y_px", "pos_jitter_px")
            },
            "drift": drift.model_dump() | {"blur_sigma_end": drift.blur_sigma_end * scale},
        },
        "vision": vision.model_dump()
        | {
            "detector": vision.detector.model_dump()
            | {"carrier_size_px": vision.detector.carrier_size_px * scale},
            "trigger_x_px": vision.trigger_x_px * scale,
            "crop": vision.crop.model_dump() | {"size_px": whole["size_px"]},
        },
    }
    return LineConfig.model_validate(config.model_dump() | changes)
