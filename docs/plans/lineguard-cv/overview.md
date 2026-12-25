# LineGuard-CV — Implementation Plan

> **For the coding agent:** verify every completed task by running `make check` and
> reading its output before marking the task done. Rules are in `AGENTS.md`.

**Goal:** Build an in-line visual inspection station in software, from simulated conveyor
video to an OK / NOK signal at a mock PLC, with measured accuracy and latency.

**Architecture:** A simulator (the test bench) feeds a frame pipeline: detector, tracker
and trigger produce one aligned crop per part; a worker scores it with a PatchCore model
exported as a two-graph ONNX bundle; the decision goes to an OPC UA PLC client, an audit
logger and a health monitor. Offline tools build, calibrate, evaluate and export the model.
Full description: [design doc](../2026-12-25-lineguard-cv-design.md).

**Stack:** Python 3.12, uv, NumPy, OpenCV, Pydantic, SciPy, PyTorch and timm (model
building only), ONNX and ONNX Runtime, asyncua, FastAPI, pytest, ruff, mypy, Docker.

**Estimate:** 118 U / 48 A (Human / Augmented story points)

---

## How this plan is organised

- Seven milestones, executed in order. M1 to M4 form a thin end-to-end slice; M5 to M7
  add integration, the trained detector and packaging.
- **Detailed task files exist for M1 only, on purpose.** Task files contain test code and
  exact commands. Writing those now for M3 to M7 would mean writing against OpenCV 5,
  asyncua 3 and the current torch ONNX exporter without having run them. Each later
  milestone therefore begins with two fixed steps:
  1. a spike in the scratchpad directory that exercises the library calls the milestone
     depends on, against the installed versions;
  2. writing `task-NN.md` files for that milestone from the task outline below, then
     owner approval.
- The task outlines below fix the scope and order of every milestone now. The acceptance
  criteria of each milestone are in section 8 of the design doc and are not repeated here.

## Milestone index

| # | Milestone | Estimate | Tasks | Status |
|---|---|---|---|---|
| M1 | Foundation and simulator (test bench) | 22 U / 10 A | 01 to 08, detailed | [PENDING] |
| M2 | Classical detection, tracking, trigger, aligned crop | 13 U / 5 A | 09 to 14, outlined | [PENDING] |
| M3 | PatchCore anomaly model, calibration, evaluation | 21 U / 8 A | 15 to 22, outlined | [PENDING] |
| M4 | ONNX bundle, parity, quantization, benchmark, streaming pipeline | 21 U / 8 A | 23 to 29, outlined | [PENDING] |
| M5 | PLC integration, fail-safe, audit, monitoring, status API | 21 U / 9 A | 30 to 37, outlined | [PENDING] |
| M6 | Trained part detector and comparison | 13 U / 5 A | 38 to 42, outlined | [PENDING] |
| M7 | Edge container, demo media, README with reports | 7 U / 3 A | 43 to 46, outlined | [PENDING] |

## Task index — M1 (detailed)

| # | Task | Main files | SP | Status |
|---|---|---|---|---|
| 01 | [Repository scaffold, tooling and CI](task-01.md) | `pyproject.toml`, `Makefile`, `.github/workflows/ci.yml`, `src/lineguard/cli.py` | 3 U / 1 A | [PENDING] |
| 02 | [Configuration schemas](task-02.md) | `src/lineguard/config/` , `configs/line.default.yaml` | 2 U / 1 A | [PENDING] |
| 03 | [Synthetic part renderer with defect injection](task-03.md) | `src/lineguard/simulator/parts.py` | 3 U / 2 A | [PENDING] |
| 04 | [Dataset interface and synthetic category writer](task-04.md) | `src/lineguard/data/mvtec.py`, `src/lineguard/simulator/dataset.py` | 2 U / 1 A | [PENDING] |
| 05 | [Conveyor scene, part providers, ground truth](task-05.md) | `src/lineguard/simulator/providers.py`, `scene.py` | 5 U / 2 A | [PENDING] |
| 06 | [Disturbances: lighting and focus drift, noise](task-06.md) | `src/lineguard/simulator/disturbance.py` | 2 U / 1 A | [PENDING] |
| 07 | [Run recorder and CLI](task-07.md) | `src/lineguard/simulator/recorder.py`, `src/lineguard/cli.py` | 3 U / 1 A | [PENDING] |
| 08 | [M1 exit: acceptance tests, coverage gate, hand-over](task-08.md) | `tests/acceptance/test_m1.py` | 2 U / 1 A | [PENDING] |

## Task outline — M2: classical detection, tracking, trigger, aligned crop

New dependency: `scipy` (core group).
Spike first: `cv2.findContours`, `cv2.minAreaRect`, `cv2.getPerspectiveTransform` and
`scipy.optimize.linear_sum_assignment` on one simulated frame.

| # | Task | Produces |
|---|---|---|
| 09 | Detection contracts and classical detector | `detection/base.py` (`Detection`, `Detector` protocol), `detection/classical.py`; tests against simulator ground truth (recall, quad IoU) |
| 10 | Kalman filter | `tracking/kalman.py`; constant-velocity model; tests on synthetic trajectories with known answers |
| 11 | Association and track lifecycle | `tracking/tracker.py`; Hungarian IoU matching, tentative / confirmed / lost; tests for missed detections and new tracks |
| 12 | Trigger line and aligned cropper | `tracking/trigger.py`, `tracking/cropper.py`; exactly-once trigger, perspective warp to a square, image-quality measures (brightness, sharpness) on the crop |
| 13 | Tracking evaluation against ground truth | `tracking/evaluate.py`; identity switches, count accuracy, crop IoU; `lineguard track-eval` command writing a report |
| 14 | M2 exit | Three seeded scenarios (nominal, full drift, maximum jitter), acceptance tests, hand-over |

## Task outline — M3: PatchCore anomaly model, calibration, evaluation

New dependency group: `train` (torch, torchvision, timm, scikit-learn).
Spike first: timm `features_only` output shapes for both backbones; device selection on
CPU and MPS; memory use for the feature matrix of one category.

| # | Task | Produces |
|---|---|---|
| 15 | Preprocessing and feature extractor | `anomaly/preprocess.py`, `anomaly/extractor.py`; layers 2 and 3, 3x3 average pooling, upsample and concatenate; shape and determinism tests with a randomly initialised backbone |
| 16 | Greedy k-centre coreset | `anomaly/coreset.py`; random projection, selection; toy-set test with hand-computed result |
| 17 | Memory bank and scoring | `anomaly/patchcore.py`; build, save, load, patch and image scores; comparison with a NumPy brute-force reference |
| 18 | Heatmap | `anomaly/heatmap.py`; upsampling, Gaussian smoothing, colour overlay for audit images |
| 19 | Splits and threshold calibration | `anomaly/splits.py`, `anomaly/calibration.py`; three modes; disjointness test; synthetic defect injection reusing the part defect functions |
| 20 | Metrics with bootstrap intervals | `anomaly/metrics.py`; image and pixel AUROC, F1, FPR at fixed recall, seeded bootstrap |
| 21 | Evaluation harness and reports | `lineguard build`, `lineguard calibrate`, `lineguard evaluate`; JSON and Markdown reports under `docs/reports/`; backbone and coreset ablation |
| 22 | M3 exit | Synthetic sanity gate, MVTec AD reproduction check (owner downloads the dataset), in-line track evaluation through the M2 path, hand-over |

## Task outline — M4: ONNX bundle, parity, quantization, benchmark, streaming pipeline

New dependencies: `onnxruntime` (core group), `onnx` (`train` group).
Spike first: export of the extractor and of a MatMul / ReduceMin / Resize scorer with the
installed exporter; static quantization of the extractor; ONNX Runtime thread options.

| # | Task | Produces |
|---|---|---|
| 23 | Extractor and scorer export | `export/onnx_export.py`; fixed input shape, pinned opset |
| 24 | Bundle format and loader | `export/bundle.py`, `runtime/bundle.py`; `bundle.json`, hash check, mismatch error |
| 25 | Runtime inference and parity tests | `runtime/session.py`; ONNX Runtime inference without torch; FP32 parity test |
| 26 | INT8 quantization flow | `export/quantize.py`; calibrate, quantize, rebuild bank, recalibrate threshold |
| 27 | Latency profiler and benchmark | `pipeline/profiler.py`, `lineguard bench`; per-stage p50 / p95 / p99; FP32 against INT8, thread counts, coreset ratios |
| 28 | Streaming pipeline | `pipeline/clock.py`, `pipeline/orchestrator.py`, `lineguard run`; worker thread, bounded queue, deadline watchdog, synchronous mode |
| 29 | M4 exit | Determinism test, core-only CI job, benchmark report, hand-over |

## Task outline — M5: PLC integration, fail-safe, audit, monitoring, status API

New dependency groups: `plc` (asyncua), `api` (fastapi, uvicorn).
Spike first: asyncua server and client in one process inside pytest; node creation,
write, subscription or polling, clean shutdown; behaviour when the server stops.

| # | Task | Produces |
|---|---|---|
| 30 | Result sink protocol and OPC UA node model | `plc/sink.py`, `plc/nodes.py` |
| 31 | Mock PLC server | `plc/mock_server.py`; heartbeat, photo-eye presence signal, sequence-lock read, result matching, shift register, reject gate with the no-result rule; `lineguard plc-mock` |
| 32 | Vision-side client | `plc/client.py`; single-request result write, acknowledgement wait, heartbeat watchdog, fault state, reconnect with backoff and sequence resynchronisation |
| 33 | Fail-safe integration and fault injection | End-to-end tests: suppressed detection, vision heartbeat stop, PLC outage and restart, torn-read protection |
| 34 | Audit logger | `audit/schema.py`, `audit/writer.py`; atomic writes, JSONL index, sampled OK parts |
| 35 | Health monitoring | `monitoring/drift.py` (KS, PSI), `monitoring/charts.py` (EWMA, p-chart), `monitoring/alerts.py`, `monitoring/time_to_limit.py` |
| 36 | Status API | `api/app.py`; `/healthz`, `/status`, `/metrics`, `/nok/latest` |
| 37 | M5 exit | Integration tests with in-process server, drift scenarios, hand-over |

## Task outline — M6: trained part detector and comparison

Spike first: training step on MPS and CPU for the chosen backbone; ONNX export of the
three-head network.

| # | Task | Produces |
|---|---|---|
| 38 | Training data from the simulator | `detection/dataset.py`; domain randomisation (belt texture, lighting, blur, noise, distractors); labels from ground truth; deterministic generation |
| 39 | Model and loss | `detection/centernet.py`; centre heatmap, size and offset heads; focal and L1 losses; target encoding tests |
| 40 | Training loop and evaluation | `lineguard detector-train`; seeded training, checkpoints, validation metrics; training report |
| 41 | ONNX export and learned detector runtime | `detection/learned.py`; fixed-shape outputs, NumPy peak decoding, parity test, `detector.kind` configuration switch |
| 42 | M6 exit | Comparison report against the classical detector at three drift severities, M2 gates with the learned detector, hand-over |

## Task outline — M7: edge container, demo media, README with reports

| # | Task | Produces |
|---|---|---|
| 43 | Edge container | `docker/Dockerfile.edge`; core dependencies only; check that torch is absent |
| 44 | Demo command and media | `lineguard demo`; annotated video (boxes, track ids, heatmap inset, PLC state) from synthetic parts; GIF under `docs/media/` |
| 45 | README with results | Benchmark and accuracy tables linked to `docs/reports/`, failure analysis, limits of the simulation |
| 46 | Release check | Clean-clone run of the quick start, CI green, tag `v0.1.0` on owner request |

## Requirement coverage

| Requirement | Milestone |
|---|---|
| FR-01, FR-02 | M2 |
| FR-03, FR-04, QT-01 to QT-04 | M3 |
| FR-05, FR-06b, FR-07, FR-08, FR-09, FR-10, FR-11 | M5 |
| FR-06a | M4 |
| FR-12, FR-13 | M1 (data and simulator), M3 (model on both sources) |
| FR-14 | M4 (core-only CI job), M7 (container) |
| FR-16 | M4 |
| FR-15 | M2 (baseline), M6 (trained detector and comparison) |
| NFR-01 | M5 |
| NFR-02, NFR-03, NFR-10 | M4 (NFR-02 re-measured in M5) |
| NFR-05 | M3 |
| NFR-04 | M1, then every milestone |
| NFR-06, NFR-08, NFR-09 | M1, then every milestone |
| NFR-07 | M4 (bundle hash), M5 (audit records) |
