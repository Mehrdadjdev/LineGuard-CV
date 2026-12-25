# Journal

Hand-over log between working sessions. Rules for writing it are in `AGENTS.md`.

## Current state

| Field | Value |
|---|---|
| Phase | Implementation |
| Active milestone | M4 — ONNX bundle, parity, quantization, benchmark, streaming pipeline |
| Next task | `docs/plans/lineguard-cv/m4.md` |
| Working today | `lineguard gen-data`, `simulate`, `track-eval`, `evaluate` |
| Blocking items | None |

## Log

### 2026-12-26 — M3: PatchCore, calibration, evaluation

**Done**
- Tasks 15 to 22: feature extractor, greedy coreset, exact nearest-neighbour scorer,
  disjoint splits, threshold calibration, metrics with bootstrap intervals,
  `lineguard evaluate` with an offline and an in-line (belt crop) track.
- Decisions D-025 (threshold in the middle of the gap) and D-026 (a dataset must prove its
  origin before a report names it).

**Verification evidence**
- Default test run: 200 passed (includes the first M4 tests); mypy and ruff clean.
- M3 acceptance: 3 passed, including the comparison with the published result.
- MVTec `metal_nut`, WideResNet-50-2, 10% coreset, 100% bank: image AUROC 0.999
  (published 1.000), pixel AUROC 0.986 (published 0.984).

**What the numbers do not show**
- Synthetic parts are separated perfectly by every greedy variant. That confirms the
  plumbing and says nothing about accuracy on real parts.
- On `metal_nut` the deployed threshold rests on one defective part, and the evaluation half
  has 11 good parts. ResNet-18 rejects 29% of good parts at that threshold, WideResNet-50-2
  2%. AUROC hides this difference (0.996 against 1.000).

**Problems found on the way**
- The first synthetic report was labelled as MVTec data. Unknown sources are now refused.
- A threshold placed exactly on the weakest calibration defect lost recall on new parts.

**Next step**
- M4.


### 2026-12-26 — M2: detection, tracking, trigger, crop

**Done**
- Tasks 09 to 14: classical detector, Kalman filter, Hungarian IoU tracker, trigger line,
  perspective cropper, report writer with provenance, `lineguard track-eval`.
- Design corrected after a second independent review (decision D-024).
- One plan file per milestone from here on (decision D-023).

**Verification evidence**
- `make check`: 140 passed, 94% coverage. CI green.
- `pytest tests/acceptance -m slow -n 3`: 6 passed.
- `docs/reports/tracking.md`: 3 scenarios of 200 parts, every part triggered once and in
  order, no identity switches, lowest quad IoU 0.974, frame loop p95 1.1 ms.

**Problems found on the way**
- `.gitignore` contained `data/`, which also matched `src/lineguard/data`. The package was
  missing from the repository and ruff skipped it too, because it honours `.gitignore`.
  CI caught it. The patterns are now anchored to the repository root.
- Drawing fresh Gaussian noise took 9 of 12 ms per simulated frame. Noise now comes from a
  precomputed field at a random offset per frame: 3 ms per frame. Frame hashes from
  before this change are no longer valid.

**Next step**
- M3 spike.


### 2026-12-26 — M1: foundation and simulator

**Done**
- Tasks 01 to 08: package and CI, configuration schemas, synthetic part renderer, dataset
  scanner and writer, conveyor scene with ground truth, drift and noise, recorder and CLI,
  acceptance tests, network guard and coverage gate.

**Verification evidence** (macOS arm64, Python 3.12.13, OpenCV 5.1.0, NumPy 2.5.5)
- `make check`: 88 passed, 97% coverage, ruff and mypy clean.
- `pytest tests/acceptance -m slow`: 5 passed.
- `lineguard simulate --duration 10`: 300 frames, 10 parts, 2 defective,
  frames sha256 `7b258795074a8adf`. The video was opened and inspected.

**Deviations from the task files**
- Surface defects (dent, stain) are placed clear of the bolt holes. The first version could
  put a dent on a hole, which hid most of it.
- Parts on the belt use their own seed range. With the seeds first planned, a simulated run
  would have shown the same parts that `gen-data` writes as training images.

**Next step**
- M2: spike on contour and assignment functions, then task files 09 to 14.


### 2026-12-25 — Project definition and planning

**Done**
- Requirements specification written: `docs/requirements.md` (FR-01 to FR-16, NFR-01 to NFR-10, QT-01 to QT-04).
- Design written: `docs/plans/2026-12-25-lineguard-cv-design.md` (architecture, algorithms, decisions D-001 to D-022, acceptance criteria per milestone, risks).
- Implementation plan written: `docs/plans/lineguard-cv/overview.md`, with detailed task files for M1.
- Repository conventions written: `AGENTS.md`, `CLAUDE.md`, this journal, `.gitignore`, `.python-version`.

**Verification evidence**
- `uv pip compile` for Python 3.12 and 3.13 on macOS arm64 resolves the full dependency set:
  torch 2.11.0, torchvision 0.26.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.23.2,
  opencv-python-headless 5.1.0.95, numpy 2.5.5, scipy 1.18.1, pydantic 2.14.4,
  asyncua 3.0.1, fastapi 0.168.5, scikit-learn 1.10.0. Nothing was installed.
- MVTec AD licence confirmed as CC BY-NC-SA 4.0 on the MVTec dataset page.

**Decisions**
- D-001 to D-022, recorded in the design doc.
- An independent review of the first design draft found seven blocking gaps (fail-safe holes in the PLC interface, an ambiguous threshold protocol, contradictory audit criteria, requirements without acceptance criteria). All were fixed in the design and requirements before any code was written; the main change is that the PLC, not the vision station, owns the fail-safe rule "no result means reject".
- Detailed task files for M2 to M7 are deliberately not written yet. Each is written at the
  start of its milestone, after a spike against the installed library versions
  (OpenCV 5, asyncua 3 and the current torch ONNX exporter are major versions whose
  behaviour must be checked first).

**Open questions**
- Per-category image counts of MVTec AD are not assumed anywhere; the loader reports them
  when the dataset is first scanned (M3).

**Next step**
- M1 task 01.
