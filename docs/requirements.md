# LineGuard-CV — Requirements Specification

Status: baseline v1 (2026-12-25). Changes go through `docs/DECISIONS.md`.

This document plays the role of a user requirements specification (URS) for an in-line
visual inspection station. Every design choice in
[the design doc](plans/2026-12-25-lineguard-cv-design.md) traces back to an ID here.

## 1. Reference scenario

A transfer line moves metal parts on square workpiece carriers under a fixed overhead
camera. The vision station must decide OK / NOK for every part and hand the decision to
the line PLC early enough for a downstream reject gate to act.

Everything physical is simulated: the camera, the belt, the PLC and the reject gate.
The simulator is the project's software test bench (the equivalent of a hardware-in-the-loop
rig) and is the only way faults such as lighting decay, defocus or a PLC outage are injected.

| Parameter | Nominal value | Note |
|---|---|---|
| Camera | 1280 x 720 px, 30 fps, global shutter | Fixed, overhead |
| Belt direction / speed | left to right, 480 px/s (16 px/frame) | Configurable |
| Carrier size / pitch | 288 px square / 480 px | One part per carrier |
| Throughput | 60 parts/min (takt 1.0 s) | speed / pitch |
| Trigger line | x = 640 px | A part is inspected when its centre crosses this line |
| Reject gate | x = 1264 px | The leading edge of a carrier is at x = 784 at trigger time and reaches the gate 480 px, or 1.0 s, later |
| Decision deadline | 500 ms from the trigger frame to the result being written to the PLC | Leaves 500 ms for acknowledgement, PLC logic and the actuator |

## 2. Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | Detect and track every carrier crossing the field of view and assign it a unique `part_id`, increasing by one in trigger order. |
| FR-02 | Inspect each part exactly once, when its track crosses the trigger line, on an aligned crop of the carrier. |
| FR-03 | Classify each part OK or NOK with a model that was built from defect-free samples only. |
| FR-04 | Produce a defect localisation heatmap for every part whose inspection completes. |
| FR-05 | Publish `part_id`, result, score and trigger timestamp to the PLC over OPC UA using a handshake (result ready / acknowledged). Each part is published at most once. |
| FR-06 | Fail safe. (a) A part whose inspection does not complete before the decision deadline, or that cannot be queued, is published as `UNINSPECTED`. (b) The PLC rejects every part that is NOK, UNINSPECTED, or that reaches the reject gate with no result latched for it, whatever the reason (missed detection, lost track, communication loss, vision station down). |
| FR-07 | Exchange heartbeats with the PLC in both directions. Each side detects the loss of the other's heartbeat and raises a fault state or alarm. |
| FR-08 | Write an audit record for every part that is NOK, UNINSPECTED or not acknowledged by the PLC: crop image, JSON metadata that identifies the model bundle and configuration used, and the heatmap overlay when inference completed. |
| FR-09 | Monitor station health while running: anomaly-score distribution shift, image brightness and sharpness, and NOK-rate trend; raise alerts with warning and critical severity. |
| FR-10 | Estimate the number of parts remaining until a monitored image-quality signal leaves its validated range (predictive-maintenance signal for illumination and focus). |
| FR-11 | Expose read-only status and metrics over HTTP. |
| FR-12 | Run the complete pipeline and test suite without any downloaded dataset, using generated synthetic parts. |
| FR-13 | Support MVTec AD categories through the same data interface as synthetic parts. |
| FR-14 | Run inference at the edge without PyTorch installed (ONNX Runtime only). |
| FR-15 | Provide a trained part detector and a classical baseline behind one interface, with a measured comparison. |
| FR-16 | Provide FP32 and INT8 variants of the feature extractor with a measured accuracy and latency comparison. |

## 3. Non-functional requirements

| ID | Requirement | Verification |
|---|---|---|
| NFR-01 | No part passes the reject gate as good unless an OK result for it was acknowledged before it arrived. A result later than the 500 ms deadline is never delivered as OK. | Fault-injection tests |
| NFR-02 | Design target: decision latency p95 at or below 150 ms on the reference laptop CPU. This is a target to be measured, not a claim. | Benchmark report (M4 without PLC write, M5 including it) |
| NFR-03 | Sustain nominal throughput (60 parts/min) in real time with every part receiving a result. | Live-clock run on the reference laptop, recorded in the benchmark report |
| NFR-04 | Determinism: with a fixed seed and the simulated clock, two runs produce identical ground truth, identical frames and identical decisions. | Unit and integration tests |
| NFR-05 | Portability: model building runs on CPU and Apple MPS with matching results; the device selection also accepts CUDA, which this project does not verify for lack of hardware. Inference runs on CPU through ONNX Runtime. | CI on Linux CPU; local CPU against MPS comparison |
| NFR-06 | Reproducibility: locked dependencies, seeded data generation, every reported number regenerable by one documented command. | Report files carry command, seed, versions |
| NFR-07 | Traceability: every result and audit record carries the model bundle hash and configuration hash. Changing the threshold changes the bundle hash. | Schema and hash tests |
| NFR-08 | Tests need no network access and no proprietary data. | A test fixture blocks non-loopback sockets |
| NFR-09 | Line coverage of at least 85%, enforced by `make check` from the end of M1. | `pytest --cov-fail-under=85` |
| NFR-10 | Design target: the per-frame stages (detect, track, trigger) take at most 20 ms at p95 on the reference laptop. In live mode a frame that arrives while the previous one is still being processed is dropped and counted. | Benchmark report; dropped-frame test |

## 4. Quality targets and how they are reported

| ID | Target | Reporting rule |
|---|---|---|
| QT-01 | Operating point chosen for defect recall of at least 99% (escapes are the expensive error). | The threshold is fixed on a calibration split and reported on a disjoint evaluation split. |
| QT-02 | False-reject rate at that operating point is reported, with a 95% bootstrap confidence interval. | No target value is set before measurement. |
| QT-03 | Image-level AUROC on MVTec AD `metal_nut` under the standard protocol reproduces the published PatchCore result for the same backbone and coreset ratio. | Pass when the measured AUROC is no more than 0.02 below the published figure. The figure, with its table number in the paper, is recorded in the report. |
| QT-04 | Every report states its data source, `synthetic` or `mvtec`. Synthetic results show that the system works end to end; they are not accuracy claims. | Field in every report file; checked by a test |

## 5. Out of scope

- Real camera, lighting, PLC or actuator hardware.
- Supervised defect-type classification and segmentation.
- Multi-camera setups, 3D inspection, and more than one part type per line configuration.
- Cloud deployment, model registry and automated retraining.
- Safety certification. The fail-safe behaviour is a design pattern demonstration, not a certified safety function.
- Deterministic real-time signalling. A production line would drive the reject actuator from the PLC over discrete I/O or a real-time fieldbus; OPC UA is used here as the data interface between the vision station and the PLC.

## 6. Data and licensing constraints

- MVTec AD is licensed CC BY-NC-SA 4.0. It is never committed. Media committed to this
  repository (GIFs, figures) are rendered from synthetic parts only.
- Source code is MIT licensed.
