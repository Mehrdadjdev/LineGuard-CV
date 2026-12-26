# LineGuard-CV — Design

Date: 2026-12-25 · Status: approved for implementation · Estimate: 118 U / 48 A SP
(see [section 11](#11-estimate))

Normative inputs: [requirements specification](../requirements.md). IDs such as `FR-05`
and `NFR-02` refer to that file.

## 1. Goal

Build an end-to-end in-line visual inspection station in software: a simulated conveyor
feeds a real-time pipeline that detects and tracks parts, inspects each one with an
unsupervised anomaly model, reports OK / NOK to a mock PLC over OPC UA, monitors its own
health, and keeps an audit trail. The repository must run out of the box on synthetic
parts and reproduce standard results on MVTec AD.

Success means a reviewer can clone the repository, run `make demo`, watch the line run on
synthetic parts, and regenerate every number in the README.

## 2. Scope

In scope: FR-01 to FR-16, NFR-01 to NFR-10, QT-01 to QT-04.
Out of scope: section 5 of the requirements specification.

The work is seven milestones. The first four form a thin end-to-end slice; the last three
add integration, a trained detector and packaging.

| # | Milestone | Requirements closed |
|---|---|---|
| M1 | Foundation and simulator (test bench) | FR-12 and FR-13 (data and simulator side), NFR-04 (simulator), NFR-06, NFR-08, NFR-09 |
| M2 | Classical detection, tracking, trigger, aligned crop | FR-01, FR-02, FR-15 (baseline) |
| M3 | PatchCore anomaly model, calibration, evaluation | FR-03, FR-04 (model side), FR-12 and FR-13 (model side), NFR-05, QT-01 to QT-04 |
| M4 | ONNX bundle, parity, quantization, benchmark, streaming pipeline | FR-04 (runtime), FR-06a, FR-14, FR-16, NFR-02 (without PLC write), NFR-03, NFR-04 (pipeline), NFR-07 (bundle hash), NFR-10 |
| M5 | PLC integration, fail-safe, audit log, monitoring, status API | FR-05, FR-06b, FR-07 to FR-11, NFR-01, NFR-02 (with PLC write), NFR-07 (audit) |
| M6 | Trained part detector and comparison with the classical baseline | FR-15 |
| M7 | Edge container, demo media, README with reports | FR-14 (container proof), NFR-06 (final) |

NFR-09 (coverage) is enforced by `make check` in every milestone from the end of M1.

## 3. Architecture

```
                         +--------------------- test bench (simulated) ---------------------+
                         |  ConveyorSimulator: parts, belt motion, jitter, defects, drift  |
                         +---------------+--------------------------------------+-----------+
                                         | CameraFrame (image, t)               | ground truth
                                         v                                      v
  FrameSource -> Detector -> Tracker -> Trigger + Cropper              Mock PLC (OPC UA server)
                 (classical     (Kalman +   (line crossing,            photo-eye, shift register,
                  or learned)    Hungarian)  aligned crop)             reject gate, heartbeat
                                                  |                             ^
                                                  v  PartCrop                   |
                                           bounded queue                        |
                                                  |                             |
                                                  v                             |
                                          InspectionWorker                      |
                                   extractor.onnx -> scorer.onnx                |
                                                  |                             |
                                  Decision (threshold, deadline, once-only)     |
                                                  |                             |
                    +-----------------------------+----------------+            |
                    v                             v                v            |
              Audit logger                 Health monitor     PLC client -------+
           (crop, heatmap, JSON)        (score drift, image   (handshake, heartbeat)
                                         quality, NOK rate)
                                                  |
                                                  v
                                             Status API
```

Offline tools sit beside the runtime: dataset generation, model building, calibration,
evaluation, export and benchmarking. They share the same packages as the runtime.

### 3.1 Components

| Package (`src/lineguard/`) | Responsibility | Depends on |
|---|---|---|
| `config` | Pydantic schemas, YAML loading, configuration hash | pydantic, pyyaml |
| `data` | MVTec-layout scanner and image loading | numpy, opencv |
| `simulator` | Synthetic part renderer, synthetic category writer (MVTec layout), conveyor scene, drift and disturbance, video and ground-truth writers | `config`, `data` |
| `detection` | `Detector` protocol; classical detector; learned detector (ONNX inference); training code in separate modules | opencv; torch and timm in the training modules only |
| `tracking` | Kalman filter, Hungarian IoU association, track lifecycle, trigger line, aligned cropper | numpy, scipy |
| `anomaly` | Feature extractor, coreset selection, memory bank, scoring, calibration, evaluation metrics | torch, timm, scikit-learn |
| `export` | ONNX export of extractor and scorer, bundle writer, parity check, quantization | torch, onnx, onnxruntime |
| `runtime` | Preprocessing, ONNX Runtime inference of a bundle, heatmap overlay | onnxruntime, numpy, opencv |
| `pipeline` | Orchestrator, stage latency profiler, deadline handling, clock abstraction | `detection`, `tracking`, `runtime` |
| `plc` | OPC UA node model, mock PLC server, vision-side client, `ResultSink` protocol | asyncua |
| `audit` | Audit record schema, atomic record writer, index | pydantic, opencv |
| `monitoring` | Drift statistics, control charts, alert rules, time-to-limit estimate | numpy, scipy |
| `api` | Read-only FastAPI app | fastapi |
| `cli` | `lineguard` command with subcommands | argparse |

Torch rule: only `anomaly`, `export` and the training modules of `detection`
(`detection/centernet.py`, `detection/train.py`, `detection/dataset.py`) import torch.
Every other module, including `cli` at import time, must import without torch installed;
CLI handlers that need torch import it inside the handler. A CI job installs the core
dependencies only and runs the pipeline to prove it.

### 3.2 Data flow and contracts

| Contract | Fields |
|---|---|
| `Frame` (simulator output) | `index`, `t_s`, `image` (BGR uint8), `parts` (ground truth) |
| `CameraFrame` (pipeline input) | `index`, `t_s`, `image`. Carries no ground truth: the pipeline cannot read what the simulator knows. |
| `Detection` | `bbox_xyxy`, `score`, `class_id`, optional `quad` (4 corner points) |
| `Track` | `track_id`, `state` (tentative, confirmed, lost), `bbox_xyxy`, `velocity`, `age`, `hits` |
| `PartCrop` | `part_id`, `track_id`, `t_trigger_s`, `image` (256 x 256, aligned), `quality` (brightness, sharpness) |
| `InspectionResult` | `part_id`, `result` (OK, NOK, UNINSPECTED), `score`, `threshold`, `anomaly_map` (224 x 224, or none), `latency_ms` per stage, `t_trigger_s`, `bundle_hash`, `config_hash` |

### 3.3 Carriers and the two evaluation tracks

The belt carries square workpiece carriers. The simulator draws every carrier as a light
frame (default 8 px) around one dataset image, whatever the image source. The frame gives
the detector a consistent outline even when the dataset image has a dark background, and
the cropper returns the area inside the frame, so the crop is close to the original image.
With 288 px carriers the image area is 272 px, so the 224 px model input is never upsampled.

| Track | Input | Memory bank built from | Purpose |
|---|---|---|---|
| Offline | Raw dataset images | Dataset images (section 4.2) | Headline accuracy, comparison with published PatchCore |
| In-line | Crops produced by simulator, detector, tracker and cropper | Crops of the same bank images produced by the same path | Accuracy the line actually delivers, including alignment, blur and lighting effects |

The gap between the two tracks is reported; it measures what the acquisition chain costs.

Two kinds of model follow from this. The *offline* models (section 4.2) are evaluated and
never run the line. The *line bundle* is the one that is exported, benchmarked and used by
`lineguard run`, `make demo` and the PLC integration: its bank, its threshold and its
normal-validation scores all come from in-line crops, so drift monitoring compares crops
with crops.

## 4. Key algorithms

### 4.1 Anomaly model (PatchCore, implemented in this repository)

1. Preprocess: BGR to RGB, resize to 256 x 256, centre-crop 224 x 224, scale to [0, 1],
   ImageNet normalisation. One NumPy and OpenCV implementation in
   `lineguard.runtime.preprocess` is used by model building and by the edge runtime, so
   the two cannot drift apart.
2. Features: timm backbone with `features_only=True`, layers 2 and 3. Each map is smoothed
   with 3x3 average pooling (stride 1); layer 3 is upsampled bilinearly to the layer 2
   grid (28 x 28) and concatenated.
3. Memory bank: patch features of all bank images, reduced by greedy k-centre coreset
   selection. Distances for selection are computed after a seeded random projection to
   128 dimensions; the stored features keep full dimension.
4. Patch score: Euclidean distance to the nearest bank feature, computed exactly as
   `sqrt(max(|a|^2 - 2 a.b + |b|^2, 0))` in float32.
5. Image score: maximum patch score (before any smoothing).
6. Anomaly map: patch scores upsampled bilinearly to 224 x 224 and smoothed with a
   Gaussian of sigma 4, implemented as a fixed-weight convolution so that it lives inside
   the exported scorer graph.

### 4.2 Data splits, threshold calibration and reporting

Training data contain no defects, so the protocol is explicit. It is count-agnostic: the
loader reports the counts it finds and no step assumes a dataset size.

Two model builds per dataset category:

| Build | Bank images | Used for |
|---|---|---|
| Protocol build | 100% of `train/good` | Threshold-free metrics on the full test set (image and pixel AUROC). This is the standard protocol and the only build compared with published results (QT-03). |
| Deployment build | 80% of `train/good` (seeded split). The other 20% is the normal-validation set. | Threshold-dependent offline metrics. The line bundle uses the same split, applied to in-line crops. Its AUROC on the full test set is also reported. |

Threshold-dependent metrics use the deployment build and a stratified 50/50 split of
`test/*` into a calibration half and an evaluation half, repeated 5 times with seeds
`seed` to `seed + 4`. For the line bundle, repetition 0 defines the threshold that ships.

Calibration modes:

| Mode | Threshold rule | Status |
|---|---|---|
| `recall_target` | Recall on the calibration half is at least the target (default 99%); placed midway between the last required defect and the next lower score (D-025). | Default whenever the dataset has labelled defects (MVTec AD and the synthetic category both do) |
| `normal_quantile` | The empirical `1 - target` quantile of normal-validation scores, target false-reject rate 1% by default. With fewer than `1 / target` validation images the quantile is the maximum score, and the report states that the resolution is `1 / n`. | Selected explicitly; models the first day of a line with no defect samples |
| `synthetic_defects` | As `recall_target`, with positives made by injecting procedural defects into normal-validation images and negatives being the unmodified images; evaluated on the full, untouched test set. | Stretch; no milestone depends on it |

Reporting rules:

- Deployed-threshold metrics: recall, false-reject rate and F1 at the calibrated
  threshold, measured on the evaluation half only; mean over the 5 repetitions, and a 95%
  bootstrap interval (1000 seeded resamples) on repetition 0. A test asserts that the
  calibration and evaluation index sets are disjoint in every repetition.
- ROC operating points: false-reject rate at 99% and 95% recall read from the ROC curve of
  the full test set. These describe the curve, like AUROC, and are labelled "ROC operating
  point, not a deployed threshold".
- Every number is printed with its sample counts. When a calibration half holds fewer than
  100 defects, a 99% recall target means zero misses and one sample fixes the threshold;
  the report says so next to the number.
- In-line track: the bank is built from crops of the deployment-bank images, the threshold
  is calibrated on crops of the calibration half of repetition 0, and the evaluation run
  puts only the evaluation half of repetition 0 on the belt. No image is used for both.

### 4.3 Detection

Both detectors implement `Detector.detect(image) -> list[Detection]`.

- Classical baseline: threshold on the light carrier frame, morphology, contour
  extraction, minimum-area rectangle. Deterministic and fast; provides the corner quad.
- Learned detector (M6): CenterNet-style heads (centre heatmap, size, offset) on a timm
  ResNet-18 at 640 x 360 input and output stride 4, trained on simulator frames with
  domain randomisation (belt texture, lighting, blur, noise, distractor objects). Labels
  come from simulator ground truth, so no manual annotation is needed. The ONNX graph has
  fixed-shape outputs; peak decoding runs in NumPy.

The comparison (M6) measures the detection stage only: recall, average precision, centre
error and latency. The corner quad used for cropping is refined by the classical contour
step inside the detected box for both detectors, so crop quality is not what the
comparison is about. The learned detector is trained on synthetic scenes and no claim is
made about transfer to real cameras.

### 4.4 Tracking, trigger and crop

Defaults, all configurable: `min_hits = 3`, `max_age = 5` frames, IoU gate 0.3.

- Kalman filter with constant-velocity state `[cx, cy, w, h, vx, vy]`.
- Association by Hungarian assignment on IoU cost (`scipy.optimize.linear_sum_assignment`);
  pairs below the IoU gate are left unmatched.
- Lifecycle: tentative until `min_hits` consecutive matches, removed after `max_age` misses.
- Trigger: a confirmed track fires once when its centre crosses the trigger line.
  `part_id` is assigned at trigger time, counting from 0.
- Crop: the quad is ordered so that the carrier is rotated by the angle of smallest
  magnitude (carriers are mounted within 45 degrees of upright, so the four-way ambiguity
  of a square is resolved), the frame is removed, and the inside is warped to 256 x 256
  by a perspective transform.

### 4.5 Edge bundle

A model bundle is a directory:

| File | Content |
|---|---|
| `extractor.onnx` | Backbone and feature aggregation; FP32 or INT8 |
| `scorer.onnx` | Memory bank as an initializer, nearest-neighbour distance, upsampling, Gaussian convolution; FP32. Operators: MatMul, ReduceSum, ReduceMin, Max, Sqrt, Resize, ReduceMax, Conv and arithmetic. |
| `bundle.json` | Preprocessing parameters, backbone name, coreset ratio, threshold, calibration mode, the normal-validation scores (the reference sample for drift monitoring), SHA-256 of both graphs, creation command, seed, library versions, data source |

The bundle hash is the SHA-256 of the two graph files and of the canonical JSON of
`bundle.json` (the hash field itself excluded), truncated to 12 hexadecimal characters.
Changing the threshold therefore changes the bundle hash (NFR-07).

The bank is valid only for the extractor it was built with: `bundle.json` records both
graph hashes, and loading a pair that does not match raises an error. For INT8 the order
is: quantize the extractor (static, QDQ, calibrated on bank images), extract features with
the quantized extractor, rebuild the bank, recalibrate the threshold.

Where bundles come from: none is committed. `make demo` generates synthetic data, builds
and exports a bundle (the pretrained backbone is downloaded once on first use), and runs
the line. The edge container gets its bundle from a builder stage of the same Dockerfile.

### 4.6 Real-time pipeline and fail-safe

Threads:

| Thread | Work |
|---|---|
| Main | Frame loop: read frame, detect, track, trigger, crop, enqueue; then check deadlines |
| Inspection worker | Dequeue a crop, run extractor and scorer, hand the result to the decision step |
| PLC adapter | Runs the asyncua event loop; the pipeline calls a thread-safe `publish()`. asyncio is confined to this thread. |
| API server | Serves a read-only snapshot |

Rules:

- The queue between trigger and worker is bounded (default 2). A crop that cannot be
  enqueued is published as UNINSPECTED immediately. A crop whose deadline has already
  passed when it is dequeued is dropped without inference.
- Once-only publication: each part has a state, `pending` or `published`, changed under a
  lock. The first of "worker result ready" and "deadline reached" wins. A worker result
  that arrives after the deadline is not published; it is written to the audit record of
  that UNINSPECTED part as a late result.
- Frame dropping (live mode): if a frame arrives while the previous one is still in the
  main loop, it is dropped and counted (NFR-10). A part lost through dropped frames gets
  no result and is rejected by the PLC (section 4.7).
- The clock is injected. Tests use a simulated clock and process inline, which makes runs
  deterministic (NFR-04). Live mode uses the monotonic system clock.
- A profiler records per-stage latency for every part: detect, track, crop, extract,
  score, publish, and the trigger-to-publish total; and the frame-loop time per frame.

### 4.7 PLC interface

OPC UA address space under `LineGuard/Station1`:

| Node | Type | Writer | Meaning |
|---|---|---|---|
| `VisionHeartbeat` | UInt32 counter | Vision | Incremented every 200 ms |
| `PlcHeartbeat` | UInt32 counter | PLC | Incremented every 200 ms |
| `PartId` | UInt32 | Vision | Part the result belongs to |
| `Result` | Byte | Vision | 0 none, 1 OK, 2 NOK, 3 UNINSPECTED |
| `Score` | Float | Vision | Anomaly score |
| `TriggerTimeMs` | UInt64 | Vision | Trigger time of the part, in milliseconds on the line clock |
| `ResultSeq` | UInt32 | Vision | Two-phase counter: odd while the fields are being written, even when the result is ready |
| `AckSeq` | UInt32 | PLC | Set to `ResultSeq` when the PLC has latched the result |
| `StationState` | Byte | Vision | 0 init, 1 ready, 2 fault |
| `PlcAlarm` | Byte | PLC | 0 none, 1 vision heartbeat lost |
| `NoResultRejects` | UInt32 counter | PLC | Parts rejected at the gate because no result was latched for them |
| `UnmatchedResults` | UInt32 counter | PLC | Results that matched no open part slot |

Defaults, all configurable: heartbeat period 200 ms, heartbeat timeout 1.0 s on both
sides, acknowledgement timeout 200 ms, result matching window 150 ms, reconnect backoff
0.5 s doubling to a maximum of 4 s.

Vision side (client):

1. The client sets `ResultSeq` to the next odd value, writes the four result fields, then
   sets `ResultSeq` to the next even value. The decision deadline (500 ms) ends at this
   last write.
2. The client then waits for `AckSeq == ResultSeq` up to the acknowledgement timeout. It
   does not start the next write before the acknowledgement or the timeout. A timeout is
   counted and recorded in the audit record (`delivered = false`); the station continues.
3. On connect and reconnect the client reads `ResultSeq` from the server and continues
   from that value, so a PLC restart cannot desynchronise the sequence.
4. `StationState` is `ready` when a bundle is loaded and the PLC heartbeat is changing,
   `fault` otherwise. It is local state, mirrored to the node whenever connected.
5. While the PLC is unreachable, inspection continues so that audit records exist;
   results are recorded as undelivered.

PLC side (mock server):

1. Part presence is known to the PLC independently of the vision station: a simulated
   photo-eye at the trigger line, driven by simulator ground truth, opens a slot in a
   shift register for every part and stamps it with the line-clock time. (On a real line
   the slot would be stamped with an encoder count.)
2. When `ResultSeq` changes to an even value, the PLC reads the result fields, reads
   `ResultSeq` again and discards the read if it changed in between (a sequence lock, so a
   torn read cannot be latched). An OK that arrives later than the decision deadline plus
   a 100 ms tolerance after the slot stamp is not latched, whatever the vision station
   believes about its own timing (NFR-01). The result is latched into the open slot whose stamp is within the matching
   window of `TriggerTimeMs`; with parts 1000 ms apart this is unambiguous. A result that
   matches no slot increments `UnmatchedResults`. `AckSeq` is set only when the result was
   latched (D-027).
3. A slot reaches the reject gate 1.0 s after its stamp. It passes only if an OK result is
   latched. NOK, UNINSPECTED and "no result" are rejected; "no result" also increments
   `NoResultRejects`. This single rule covers missed detections, lost tracks, dropped
   frames, undelivered results and a dead vision station (FR-06b, NFR-01).
4. If `VisionHeartbeat` stops changing for the heartbeat timeout, `PlcAlarm` is set to 1;
   it clears when the heartbeat resumes. The alarm is for the operator: safety does not
   depend on it, because of rule 3.

Results go through a small `ResultSink` protocol. The pipeline tests use an in-memory
sink; the OPC UA client is the production implementation.

OPC UA client / server communication is not deterministic. Here it carries the result
between two software components; on a production line the PLC drives the actuator itself
over discrete I/O or a real-time fieldbus, as section 5 of the requirements states.

### 4.8 Health monitoring

Statistics are evaluated on consecutive, non-overlapping windows of 200 parts (default).
An alert is raised when two consecutive windows exceed a limit and cleared when two
consecutive windows are back inside it; this hysteresis also limits the false-alarm rate
of repeated testing.

| Signal | Method | Limits |
|---|---|---|
| Anomaly-score shift | Scores below the threshold in the window against the normal-validation scores below the threshold (from `bundle.json`): two-sample KS statistic as the test, PSI as the effect size | Warning: KS p-value below 0.01. Critical: PSI above 0.25 as well. |
| Brightness, sharpness (Laplacian variance) of the crop | EWMA control chart (lambda 0.2), centre line and sigma from the parts the bundle was validated with (D-032) | Warning at 3 sigma, critical at 5 sigma or outside the configured validated range |
| NOK rate | p-chart with binomial 3-sigma control limits around the commissioning rate | Warning above the upper limit, critical above twice the upper limit |
| Time to limit | Least-squares line through the last 5 window means of brightness and of sharpness, extrapolated to the validated range limit; reported in parts | Warning when the estimate is below the configured horizon (default 2000 parts) (FR-10) |

Both sides of the score comparison are truncated at the threshold so that defective parts
in the stream do not register as drift. The module is named "health monitoring"; its
time-to-limit estimate is the predictive-maintenance signal, for illumination decay and
focus drift, and nothing broader is claimed.

### 4.9 Audit log

Audited parts are: every NOK part, every UNINSPECTED part, every part whose result was not
acknowledged by the PLC (whatever the result), and sampled OK parts.

`artifacts/audit/<run_id>/<part_id>/` holds `record.json`, `crop.png`, and `heatmap.png`
when inference completed. In `record.json` the heatmap field is null otherwise. A part is
recorded once, when it is closed: its delivery outcome is known (acknowledged, timed out
or undeliverable) and, if it was published as UNINSPECTED because of the deadline, its
worker has finished or 2 s have passed. A record directory is written under a
temporary name and renamed into place, so it is either complete or absent. After the
rename one line is appended to `artifacts/audit/<run_id>/index.jsonl`. The directories are
the source of truth: `rebuild_index()` recreates the index from them.

A configurable fraction of OK parts (default 0) is sampled into the same structure, to
give the drift analysis image evidence.

## 5. Decisions

| ID | Decision | Why | Rejected alternatives |
|---|---|---|---|
| D-001 | Python 3.12, `uv`, `src/lineguard` package, hatchling build | All dependencies resolve on 3.12 (checked 2026-12-25); a single importable package avoids top-level names such as `api` | Flat `src/<module>` layout from the first draft: collides with other packages |
| D-002 | Parts ride on square carriers with a light frame, rendered from dataset images | Keeps in-line crops comparable with dataset images; the frame makes any image source detectable | Cutting parts out and pasting on the belt: changes the background the anomaly model was built on |
| D-003 | Default backbone ResNet-18 (layers 2 and 3); WideResNet-50-2 as accuracy reference | ResNet-18 fits a CPU latency budget; WideResNet-50-2 is the published PatchCore configuration and anchors the reproduction check | EfficientNet and MobileNet families: less established for PatchCore, more quantization issues |
| D-004 | Greedy k-centre coreset, random projection to 128 dimensions, default ratio 10%; ablation at 1%, 10%, 25% | Method from the PatchCore paper; the ratio is the main accuracy / latency lever and is worth measuring | Random subsampling: kept only as a baseline row in the ablation |
| D-005 | Exact nearest-neighbour search by matrix product; no FAISS | After coreset reduction the bank is small; one fewer native dependency; the same computation exports to ONNX | FAISS: heavy dependency, no benefit at this bank size |
| D-006 | Image score is the maximum patch score | Simplest rule that works and exports cleanly | PatchCore neighbourhood re-weighting: more graph for a small gain; not implemented |
| D-007 | Protocol build and deployment build; `recall_target` default; disjoint calibration and evaluation data; bootstrap intervals | Normal-only training makes threshold choice the weakest point; the protocol must not leak, and the published comparison must use the standard protocol | Choosing the threshold on the test set: leakage. One build for everything: either breaks the standard protocol or leaves no normal-validation data |
| D-008 | Classical detector first, learned CenterNet-style detector in M6, same interface | The end-to-end slice does not wait for training; the trained model is then justified by measurement | Ultralytics YOLO: AGPL-3.0 licence and a heavy dependency. torchvision detection models: variable-shape outputs and NMS complicate ONNX export |
| D-009 | Own SORT-style tracker (Kalman and Hungarian IoU) | Motion is linear with no occlusion; about 200 lines; fully testable | ByteTrack, DeepSORT: solve problems this scene does not have |
| D-010 | Bundle of two ONNX graphs plus `bundle.json`; Gaussian smoothing inside the scorer graph | Separates extractor and scorer latency; allows INT8 extractor with FP32 scorer; one code path for scoring | Single merged graph: hides stage timings. NumPy scorer or NumPy smoothing: a second code path to keep in parity |
| D-011 | Static INT8 quantization of the extractor only; bank and threshold rebuilt in the quantized feature space | Quantization shifts features; reusing an FP32 bank would silently degrade accuracy | Dynamic quantization: weak operator coverage and performance for convolutions in ONNX Runtime |
| D-012 | Thread-based pipeline: main loop, one worker, bounded queue, injected clock, synchronous mode for tests; asyncio confined to the PLC adapter thread | Smallest design that shows backpressure and deadline handling and stays deterministic under test | Multiprocessing or an asyncio pipeline: more moving parts than the load needs |
| D-013 | OPC UA through `asyncua`; sequence-number handshake with sequence lock; two-way heartbeat; PLC-side presence signal and "no result means reject" | OPC UA is the common vendor-neutral PLC data interface; the fail-safe rule lives in the PLC, so no vision fault can pass a part | Modbus TCP only: weaker typing. MQTT only: not a PLC protocol. Safety by heartbeat alone: parts leak during the timeout |
| D-014 | Monitoring uses KS, PSI, EWMA charts and a p-chart on non-overlapping windows with hysteresis | Standard statistical process control tools that production engineers already read; KS gives the test, PSI the effect size | Learned drift detectors: unjustified at this scale |
| D-015 | File-based audit log, record directories as source of truth, JSONL index | Inspectable with standard tools, no database to run at the edge | SQLite: adds little for append-only records |
| D-016 | FastAPI app is read-only: `/healthz`, `/status`, `/metrics` (Prometheus text), `/nok/latest` | Enough to observe the station; no control surface to secure | WebSocket live view: not needed to meet FR-11 |
| D-017 | Dependency groups: core (runtime), `train`, `plc`, `api`, `dev`; extras are added in the milestone that first needs them | Edge image stays free of torch (FR-14); the lock file grows only when needed | Single flat dependency list |
| D-018 | Metrics from scikit-learn in the `train` group; bootstrap intervals implemented here | Trusted reference implementations; no reason to rewrite AUROC | Custom metric code throughout |
| D-019 | Committed media are rendered from synthetic parts only, listed in a manifest | MVTec AD is CC BY-NC-SA 4.0 and that licence follows derivatives | Committing MVTec-based GIFs under the repository's MIT licence |
| D-020 | One `lineguard` CLI with subcommands; no separate `scripts/` entry points | One discoverable entry point; subcommands are thin wrappers over tested functions | A folder of standalone scripts |
| D-021 | PatchCore implemented in this repository | The model is the core of the project and must be understood and exportable piece by piece; the method is small | anomalib: hides the method behind a framework and brings a large dependency tree. PaDiM: weaker published results. EfficientAD: needs training and is harder to reproduce |
| D-022 | No bundle or weight file is committed; `make demo` builds everything from a seed | Keeps the repository small and every artefact regenerable | Committing a demo bundle: binary in git, unclear provenance |

## 6. Error handling

| Situation | Behaviour |
|---|---|
| Invalid or unknown configuration key | Pydantic validation error at start-up; the process exits non-zero |
| Dataset category missing | `FileNotFoundError` naming the expected path and the command that generates synthetic data |
| Bundle graph hash mismatch, or bundle preprocessing different from the runtime's | Error at load; the station does not start |
| Inspection not finished at the deadline | Part published as UNINSPECTED; counter incremented; audit record written; a late result is attached to the record, never published |
| Queue full at trigger | Part published as UNINSPECTED immediately; counter incremented; audit record written |
| Frame arrives while the main loop is busy (live mode) | Frame dropped and counted |
| Track lost before the trigger line, or part never detected | No result is sent; the PLC rejects the part at the gate and increments `NoResultRejects`; the pipeline counts a lost track |
| PLC unreachable or PLC heartbeat lost | `StationState = fault`; inspection continues; results recorded as undelivered; reconnect with backoff |
| No acknowledgement within the timeout | Counted; audit record marks the result undelivered; the station continues; the PLC rejects the part if it did not latch the result |
| Audit disk write fails | Error logged and counted; inspection continues; `/healthz` reports degraded |

## 7. Test strategy

- Unit tests for every package, written before the implementation, using seeded synthetic
  inputs at reduced resolution (for example 320 x 180 frames) so that the default run
  stays fast.
- An autouse fixture blocks every non-loopback socket connection (NFR-08).
- Model plumbing tests use a randomly initialised small backbone. Tests that need
  pretrained weights or MVTec AD carry the markers `weights` and `mvtec`; long scenario
  tests carry `slow`. All three are excluded from the default run and run at milestone exit.
- PLC tests run an in-process OPC UA server on a loopback port with shortened periods and
  timeouts; they carry the marker `integration` and are part of the default run.
- Integration tests: simulator to tracker (ground-truth comparison), bundle parity from
  uint8 images, pipeline with the mock PLC, fault injection (PLC outage, slow inspection,
  suppressed detections).
- CI: lint, type check and the default test run on Linux. From M4, a build job creates a
  tiny synthetic bundle and uploads it as a CI artifact; a second job installs the core
  dependencies only (no torch), downloads that bundle and runs the pipeline on it.
- Reports under `docs/reports/` are generated by commands, never edited by hand.

## 8. Acceptance criteria

Each milestone closes only when `make check` (lint, type check, tests, and from the end of
M1 a coverage threshold of 85%) exits 0 and the listed checks hold. Numeric gates below
are engineering gates on synthetic, seeded data; they detect defects in the code and are
not accuracy claims. A gate may change only through an entry in `docs/DECISIONS.md`.

**M1**
- `lineguard gen-data` writes a category in MVTec layout with the configured counts, and the scanner returns the same counts.
- Two `lineguard simulate` runs with the same seed give byte-identical `gt.jsonl` and the same SHA-256 over all raw frames.
- Realised defect rate over 1000 simulated parts lies within three binomial standard deviations of the configured rate.
- With `brightness_gain_end = 0.6` and noise off, mean intensity at full drift is 0.6 times the undrifted mean, within 2%.
- With `blur_sigma_end = 3`, Laplacian variance at full drift is below 50% of the undrifted value.
- The socket-blocking fixture is active, and coverage is at least 85%.

**M2** (three seeded synthetic scenarios of 200 parts each: nominal, full lighting and blur drift, maximum jitter)
- Triggered part ids are exactly 0 to N-1 in order, where N is the ground-truth part count; no part triggers twice.
- Zero identity switches against ground truth.
- Nominal scenario: IoU between the crop quad and the ground-truth carrier quad has a median of at least 0.90 and a minimum of at least 0.80, and the estimated carrier angle is within 2 degrees of ground truth for every part. The other scenarios are reported.
- Detect and track latency p50 and p95 are written to a report.

**M3**
- Coreset selection on a fixed 2-D toy set returns the hand-computed points; float32 patch scores match a float64 NumPy brute-force reference within a relative tolerance of 1e-3 and an absolute tolerance of 1e-2 (float32 loses precision near zero distance); repeated builds with one seed give identical banks.
- A test asserts that calibration and evaluation index sets are disjoint for every repetition, and that the in-line protocol uses no image twice.
- On the synthetic category with pretrained ResNet-18 (`weights` marker), image AUROC of the protocol build is at least 0.95. Synthetic defects are high-contrast by construction, so a lower value indicates a defect in the code.
- `lineguard evaluate` writes `docs/reports/anomaly_<dataset>_<category>.json` and `.md` containing: `data_source`; image and pixel AUROC for both builds; recall, false-reject rate and F1 at the deployed threshold on the evaluation half (mean of 5 repetitions, bootstrap interval); ROC operating points at 99% and 95% recall; sample counts; seed; command; library versions. All reports go through one writer that refuses a report without a valid `data_source` (QT-04).
- QT-03: the MVTec AD `metal_nut` report with WideResNet-50-2 and 10% coreset records the published PatchCore image AUROC with its table number, and the measured protocol-build AUROC is no more than 0.02 below it. A miss keeps M3 open until it is resolved by a fix or by a `docs/DECISIONS.md` entry that explains the deviation.
- NFR-05: on 20 seeded synthetic images, image scores from a CPU build and an MPS build agree within a relative tolerance of 1e-3 (run locally, `weights` marker). Coreset selection always runs on the CPU, so both builds select by the same arithmetic.
- The in-line report (`docs/reports/inline_<dataset>_<category>`) gives the same metrics for the line model on belt crops, next to the offline figures, and the gap between them.
- A backbone and coreset-ratio ablation table is generated.

**M4**
- FP32 parity from uint8 BGR images, on 50 seeded images: image score relative difference at most 1e-3; anomaly map maximum absolute difference at most 1e-3 of the map range; identical decisions at the calibrated threshold.
- INT8 bundle built with rebuilt bank and recalibrated threshold; the report gives the AUROC difference and latency against FP32 (FR-16), with no parity gate. If INT8 is not faster on the test hardware, the report says so.
- Loading an extractor with a bank built for another extractor raises an error; changing the threshold in `bundle.json` changes the bundle hash (both tested).
- `lineguard bench` reports per-stage and frame-loop p50, p95 and p99 over at least 500 parts after 50 warm-up parts, with hardware, ONNX Runtime version and thread count (NFR-02, NFR-10).
- In synchronous mode two runs with one seed give identical decision lists, and every inspected part has an anomaly map of shape 224 x 224 (FR-04, NFR-04).
- An injected inspection delay longer than the deadline yields exactly one UNINSPECTED result for that part and no second result when the worker finishes; a full queue yields UNINSPECTED at trigger time (FR-06a).
- An injected slow detector in live mode increments the dropped-frame counter (NFR-10).
- NFR-03: a live-clock run of 120 parts at nominal speed on the reference laptop gives one result per ground-truth part with none UNINSPECTED; the run is recorded in the benchmark report. It is not part of CI.
- The core-only CI job runs the pipeline with torch absent.

**M5** (PLC tests use the in-process mock server)
- Every inspected part produces exactly one acknowledged result with the matching `part_id` and `TriggerTimeMs`, and the mock PLC rejects exactly the NOK and UNINSPECTED parts at the gate.
- With detections suppressed for one chosen part, that part is rejected at the gate and `NoResultRejects` increases by exactly one; no other part is affected.
- Stopping the whole vision client sets `PlcAlarm` to 1 within the heartbeat timeout plus one period, and every part that had no OK latched before the stop is rejected at the gate.
- An OK written later than the deadline plus tolerance is not latched and the part is rejected (NFR-01).
- Stopping the server makes the client report `fault` within the heartbeat timeout plus one period; every part triggered during the outage has an audit record with `delivered = false`; after the server restarts the client is `ready` again within 5 s and the next result is acknowledged.
- A result written while the previous one is unacknowledged is never latched torn: a test that interleaves writes and reads asserts that every latched record equals one written record.
- NOK and UNINSPECTED parts each have a record directory with `record.json` and `crop.png`; `record.json` validates against the schema and carries bundle and configuration hashes; `heatmap.png` exists exactly when inference completed. With OK sampling at 0, the `index.jsonl` line count equals the number of parts that are NOK, UNINSPECTED or undelivered, and `rebuild_index()` reproduces the file.
- Monitoring, on seeded inputs: a brightness ramp to 0.6 raises the brightness alert no later than 2 windows after the first window whose true gain (from the simulator) is outside the validated range; a blur ramp does the same for sharpness; a score stream shifted by one reference standard deviation raises the score alert within 2 windows; a NOK-rate step from 10% to 30% raises the rate alert within 2 windows; a 2000-part run without drift raises no alert.
- FR-10: on a linear brightness ramp, the time-to-limit estimate issued at the window where the true gain is halfway to the limit is within 30% of the true number of parts remaining.
- `/healthz`, `/status`, `/metrics` and `/nok/latest` return 200 with the documented fields; `/metrics` counters equal the pipeline totals; a POST to any of them returns 405.
- NFR-02 is re-measured with the PLC write included and added to the benchmark report.

**M6**
- Training data generation is deterministic for a seed; the training report records seed, device, epochs and final validation metrics.
- The comparison report lists recall, AP at IoU 0.5, centre error in pixels and latency for both detectors in four scenarios: nominal, half drift, full drift, and distractor objects on the belt.
- ONNX and PyTorch heatmaps agree within 1e-3 absolute on 20 seeded frames.
- With `detector.kind: learned`, the M2 nominal scenario gates still hold.

**M7**
- The edge image builds, `pip list` inside it shows no torch package, and `lineguard demo` inside it writes a video from synthetic parts.
- A test checks that every link from the README into `docs/reports/` resolves to an existing file.
- `docs/media/MANIFEST.json` lists every file in `docs/media/` with its generating command and `data_source: synthetic`; a test checks that the directory and the manifest agree.
- `make demo` runs from a clean clone.

## 9. Risks

| Risk | Mitigation |
|---|---|
| MVTec test sets are small, so threshold-dependent numbers are coarse | Count-agnostic protocol, repeated splits, bootstrap intervals, counts printed next to every number. `metal_nut` is required; other categories can be added with a command-line option and appear in the report when run |
| MVTec AD is unavailable or its download is delayed | Every milestone gate except QT-03 runs on synthetic data; QT-03 stays open, visibly, until the dataset is present, and later milestones may proceed meanwhile |
| INT8 gives no speed-up or loses accuracy on arm64 | Measured, reported as found; FP32 with graph optimisation and thread tuning remains the default bundle |
| ONNX export of the extractor or scorer hits an unsupported operator | The scorer uses a short list of basic operators; opset pinned; parity test catches silent differences |
| Library major versions (OpenCV 5, asyncua 3, current torch exporter) differ from documented behaviour | Each milestone starts with a short spike against the installed version before task files are written |
| PLC and heartbeat tests depend on wall-clock time and may be flaky | Periods and timeouts are configuration; tests shorten them and assert with margins of at least one period; tests that check which part is rejected run the mock PLC and the simulator on one stepped line clock |
| Default test run becomes slow | Unit tests at reduced resolution; long scenarios behind the `slow` marker, run at milestone exit |
| Learned detector shows no benefit over the classical baseline on a clean belt | The comparison includes drift and distractor scenarios; the result is reported either way |
| Simulator too easy, so results look better than a real line would give | In-line track reported next to offline track; simulated parts and limits stated in the README |
| Pretrained weight download unavailable in CI | Default tests use random initialisation; `weights` tests run locally |
| Scope: seven milestones | Thin end-to-end slice after M4; M5 to M7 are independent additions; each milestone ends in a working, tested state |
| Parts of the system outgrow what its maintainer can explain | Each milestone exit includes a walkthrough of the new modules; the README gains a short "how it works" paragraph per module |

## 10. Delivery protocol

- One milestone at a time. Detailed task files for a milestone are written when the
  previous milestone has passed its acceptance criteria, so that code in the plan is
  written against verified library behaviour.
- Each task follows test first, implement, verify, commit.
- At milestone exit: run `make check` and the marked tests, generate the reports, update
  `JOURNAL.md`, the roadmap in `README.md` and the plan overview.

## 11. Estimate

Story points on the Fibonacci scale, written `N U / M A`: U is the effort for a developer
working unassisted, A the effort with a coding assistant.

| Milestone | Estimate |
|---|---|
| M1 | 22 U / 10 A |
| M2 | 13 U / 5 A |
| M3 | 21 U / 8 A |
| M4 | 21 U / 8 A |
| M5 | 21 U / 9 A |
| M6 | 13 U / 5 A |
| M7 | 7 U / 3 A |
| Total | 118 U / 48 A |

Each milestone is decomposed into tasks of at most 5 U in its plan.

## 12. References

- K. Roth et al., "Towards Total Recall in Industrial Anomaly Detection" (PatchCore), CVPR 2022.
- P. Bergmann et al., "MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019. Dataset licence: CC BY-NC-SA 4.0.
- X. Zhou et al., "Objects as Points" (CenterNet), 2019.
- A. Bewley et al., "Simple Online and Realtime Tracking" (SORT), ICIP 2016.
