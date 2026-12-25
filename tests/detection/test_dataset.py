import numpy as np
import pytest

from lineguard.detection.dataset import SceneConfig, draw_distractors, make_scene


def test_scenes_are_deterministic_and_independent_of_order() -> None:
    config = SceneConfig()
    first = make_scene(3, 40, config)
    make_scene(3, 7, config)
    again = make_scene(3, 40, config)
    assert np.array_equal(first.image, again.image)
    assert np.array_equal(first.boxes, again.boxes)
    assert not np.array_equal(first.image, make_scene(4, 40, config).image)


def test_labels_cover_the_carriers() -> None:
    """The light carrier frame must be brighter than the belt just outside of the box."""
    config = SceneConfig((1.0, 1.0), 0.0, 0.0, 0, vary_world=False)
    boxes = 0
    for index in range(20):
        scene = make_scene(0, index, config)
        assert scene.image.shape == (720, 1280, 3)
        for x0, y0, x1, y1 in scene.boxes:
            boxes += 1
            middle = int((y0 + y1) / 2)
            assert scene.image[middle, round(x0 + 12) - 8 : round(x0 + 12)].max() > 150
            assert scene.image[middle, max(0, int(x0) - 6) : max(1, int(x0) - 2)].mean() < 120
            assert x1 - x0 == pytest.approx(288, abs=20)
    assert boxes > 10


def test_mirrored_scenes_keep_their_labels_aligned() -> None:
    config = SceneConfig((1.0, 1.0), 0.0, 0.0, 0)
    for index in range(16):
        scene = make_scene(1, index, config)
        for x0, y0, x1, y1 in scene.boxes:
            inside = scene.image[int(y0) : int(y1), int(x0) : int(x1)].mean()
            assert inside > scene.image[int(y0) : int(y1)].mean()


def test_distractors_never_cover_a_carrier() -> None:
    image = np.full((360, 640, 3), 40, np.uint8)
    quad = np.array([[200, 100], [300, 100], [300, 200], [200, 200]], np.float32)
    image[100:201, 200:301] = 230
    changed = draw_distractors(image, [quad], 8, np.random.default_rng(0))
    assert np.array_equal(changed[100:201, 200:301], image[100:201, 200:301])
    assert not np.array_equal(changed, image)
