"""M4 acceptance: parity on 50 images and the edge runtime without torch."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lineguard.anomaly.extractor import create_extractor  # noqa: E402
from lineguard.anomaly.scorer import Scorer  # noqa: E402
from lineguard.export.build import BuildConfig, build_line_bundle  # noqa: E402
from lineguard.runtime import BundleInspector  # noqa: E402
from lineguard.runtime.preprocess import PreprocessSpec, preprocess  # noqa: E402
from lineguard.simulator import DEFECT_TYPES, render_part, write_synthetic_category  # noqa: E402

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("m4")
    write_synthetic_category(root, n_train=20, n_test_good=6, n_test_per_defect=3, size=272)
    build_line_bundle(BuildConfig(root, "synthetic_disc", root / "bundle", pretrained=False))
    return root


def test_fp32_parity_on_50_images(root: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from lineguard.runtime import load_bundle

    bundle = load_bundle(root / "bundle")
    graph = onnx.load(str(bundle.path / "scorer.onnx")).graph
    arrays = [onnx.numpy_helper.to_array(i) for i in graph.initializer]
    bank = next(
        a if a.shape[0] == bundle.meta.bank_size else a.T
        for a in arrays
        if a.ndim == 2 and bundle.meta.bank_size in a.shape and 384 in a.shape
    )
    extractor = create_extractor("resnet18", pretrained=False, seed=0).eval()
    scorer = Scorer(np.array(bank)).eval()
    inspector = BundleInspector(bundle)
    defects = (None, *DEFECT_TYPES)
    for k in range(50):
        image = render_part(900_000 + k, 256, defects[k % len(defects)]).image
        with torch.no_grad():
            batch = torch.from_numpy(preprocess([image], PreprocessSpec()))
            score, expected = scorer(extractor(batch))
        result = inspector.infer(image)
        assert result.score == pytest.approx(float(score[0]), rel=1e-3)
        reference = expected[0].numpy()
        assert np.abs(result.anomaly_map - reference).max() <= 1e-3 * np.ptp(reference)
        threshold = bundle.meta.threshold
        assert (result.score >= threshold) == (float(score[0]) >= threshold)


def test_line_runs_with_training_libraries_blocked(root: Path) -> None:
    code = f"""
import sys

class Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "timm", "onnx", "sklearn"):
            raise ModuleNotFoundError(name)

sys.meta_path.insert(0, Blocked())
from lineguard.cli import main
sys.exit(main(["run", "--bundle", {str(root / "bundle")!r}, "--duration", "4"]))
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "'parts': 3" in done.stdout
