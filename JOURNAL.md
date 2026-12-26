# Journal

Hand-over log between working sessions. Rules for writing it are in `AGENTS.md`.

## Current state

| Field | Value |
|---|---|
| Phase | `v0.1.0` released; M9 added after it |
| Active milestone | None (M9 closed) |
| Next task | None fixed; ideas under "Open" in the latest entries |
| Working today | Everything listed by `uv run lineguard --help`; `make demo` |
| Blocking items | None |

## Log

### 2026-12-26 — M9: pixels per part

**Done**
- Tasks 51 and 52: camera scale, `configs/line.camera2x.yaml`, `build --config`. A bundle knows its
  pixels per part and is refused by a line with another camera (D-036).
- Task 53: `lineguard camera-study` with reports for `screw` and `metal_nut`, live run included.
- Task 54: 200 random splits instead of 5 in all accuracy reports (D-037).
- `LICENSE` names the copyright holder in full.

**Findings**
- The rule set before the study is not met: no clear gain in ranking quality for both backbones.
  The reference line keeps 256 pixels per part.
- Examined afterwards: on `screw`, more pixels lower the false-reject rate by 14 to 24 points.
- **Correction of published figures.** Five splits were too few. The README had claimed 15.2%
  false rejects for `screw` on original images; it is 37.2%. In the headline table for
  `metal_nut`, WideResNet-50-2 rejects 6.9% (not 1.8%) and ResNet-18 18.8% (not 29.1%). The tag
  `v0.1.0` still contains the old figures.

**Verification evidence**
- At 256 pixels per part the study reproduces all scores of the reports from M8.
- Default frames: same sha256 as the code of `main` before M9 (`5d8673c792c7b41c`). The value in the
  M1 entry is older than D-031. Hashes of the three existing bundles unchanged.
- Anomaly reports: nothing changed but the figures over splits.
- The input size and camera reports were computed again from the scores and times stored by the
  studies. The live run on `metal_nut` used 384 pixels, the choice of the first 5 splits; a new
  run would use 224, which is faster.

**Open**
- `screw` is still not solved. Next idea: uneven light, glare and motion blur in the simulator, so
  that the benefit of a better camera can be judged fairly.

### 2026-12-26 — Release `v0.1.0`

**Done**
- The owner accepted milestone M8 and decision D-035 after the fact.
- Tag `v0.1.0` set on `c9dcfa7` at the owner's request. The merged branches were deleted.

**Verification evidence**
- CI run 51889795801 for `c9dcfa7`: `check`, `edge-runtime` and `edge-container` passed.
- Before deletion, `git branch --no-merged origin/main` listed no branch.

### 2026-12-26 — M8: second real part, input size

**Done**
- Task 47: `screw` evaluated. The published AUROC is reproduced (QT-03 rule met), but about
  half of the good parts are rejected at the threshold for 99% recall.
- Task 48: `lineguard build --input-size N --max-bank N`; the runtime follows the
  preprocessing stored in the bundle (D-035).
- Task 49: `lineguard input-size` and reports for `screw` and `metal_nut`.
- README is now generated in the repository: `tools/readme.template.md`, `make readme`, and a
  test that fails when it does not match the reports.

**Verification evidence**
- `metal_nut` evaluated again after task 48: JSON identical to the report before it.
- `make check`: 324 passed, 95% coverage. Acceptance tests with weights and MVTec AD: 13 passed.
- Default bundles for generated parts and `metal_nut`, built again after the change: same graph
  hashes, threshold and scores. Benchmark, robustness and station reports therefore stay valid.
- A bundle from before this change still runs. A 384 pixel bundle ran live with an audit log.

**Findings**
- `screw`: 384 instead of 224 pixels improves AUROC and the false-positive rate at 95% recall
  for both backbones, on belt crops and on original images. No build is ready for production.
- With size and threshold chosen on one half of the parts and judged on the other, ResNet-18
  still rejects 46% of the good screws on belt crops and 15% on the original images.
- `metal_nut`: no clear effect of the input size. An earlier trial had suggested one; it did
  not hold in complete bundles.
- Threshold from good parts only (held-out training parts, 1% allowed): works on `metal_nut`,
  misses more than a third of the defective parts on `screw`. The false-reject rate is often
  above the allowance. This is chance, not a shift between training and test images: over
  five folds it varied between 0 and 14% on `metal_nut`, with similar median scores. Now a section of every anomaly
  report; all other numbers of the three reports stayed identical.
- Turning the parts to a standard pose gave mixed results in the trial and was not adopted.

**Problems found on the way**
- The CI run of the commit that closed M7 (`b366ecd`) failed. A test advanced the clock before
  the worker had taken the part, which a slow runner exposed. The pipeline was right; the
  test now waits for the worker.
- The run of `0caee63` failed as well: on the runner, the simulated PLC needed about 8 s to
  start again, longer than the outage test ran. The belt of that test now runs until results
  are acknowledged again. With a restart delayed by 9 s the old test fails and the new passes.

**Open**
- A camera model with more pixels per part, then `screw` again.

### 2026-12-26 — M4 to M7: edge runtime, PLC, trained detector, container

**Done**
- M4: ONNX bundle (extractor and scorer), INT8 variant, streaming pipeline with one result
  per part, benchmark.
- M5: OPC UA client and simulated PLC, fail-safe gate, audit log, health monitoring, status
  API, robustness sweep, station report. Decisions D-027 to D-034.
- M6: CenterNet-style detector trained on simulated scenes, compared with the classical one.
- M7: edge container, demo video and GIF, README with results.
- Two independent reviews of the code and of the evaluation. Every finding that could be
  reproduced was fixed; the ones that changed numbers are listed in D-034.

**Verification evidence**
- `make check`: 308 passed, 95% coverage. Acceptance tests of M1 to M6, including those that
  need MVTec AD and trained weights: 13 passed.
- CI: tests, a run with the core dependencies only, and the edge container (864 MB, no
  PyTorch) with a demo video and a live run against the simulated PLC.
- Live run of 120 parts with the PLC: all acknowledged, trigger to acknowledgement p95 60 ms.
- Drift scenarios: focus alert before the first good part is rejected; no alert without
  drift; no defect passed the gate in any scenario.
- All reports in `docs/reports/` were generated after the last change to the code they
  measure.

**Problems found on the way**
- A NaN score was published as OK (D-033). Now UNINSPECTED.
- A camera error stopped the frame loop without a message. It now ends the run.
- The monitoring raised false score alarms on generated parts. The cause was in the
  simulator: belt parts were sharper than the training images (D-031).
- The first robustness sweep blurred after the sensor noise and gave wrong limits (D-034).
- Worker processes hung on Linux in CI, never on macOS: Linux copies the parent process,
  including the locks of its threads. All pools now start fresh processes.
- `sys.modules["torch"] = None` in a test broke SciPy's lazy lookup; an import hook blocks
  the training libraries instead.

**Open**
- Uneven light, glare and motion blur in the simulator.
- OPC UA with certificates and user login.
- Latency on an industrial PC.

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
