# LineGuard-CV

[![ci](https://github.com/Mehrdadjdev/LineGuard-CV/actions/workflows/ci.yml/badge.svg)](https://github.com/Mehrdadjdev/LineGuard-CV/actions/workflows/ci.yml)

An in-line visual inspection station, built end to end in software: conveyor video in,
OK / NOK to a PLC out, with an unsupervised anomaly model, a CPU-only edge runtime, health
monitoring and an audit trail in between.

![Annotated run of the simulated line](docs/media/demo.gif)

*Simulated camera, belt and PLC with generated parts. The detection, tracking, anomaly
model and decision logic in the video are the real implementation.*

## What it does

A camera watches metal parts on a conveyor. For every part, the station has to decide
within a fixed time whether it is good, and tell the line controller, so that a reject gate
can remove the bad ones.

- **Detects and tracks** each part and triggers exactly one inspection per part.
- **Inspects** it with PatchCore, implemented here from the paper. The model is built from
  good parts only. A few defective parts are used to set the threshold.
- **Runs on ONNX Runtime**, without PyTorch on the edge device.
- **Talks to the PLC over OPC UA** with a sequence handshake and a heartbeat in both
  directions. The PLC opens the gate only for an OK that arrived in time. Everything else is
  rejected: a late result, a missed part, a crashed vision process or a broken connection.
- **Watches itself**: brightness, sharpness, anomaly scores and NOK rate, with an estimate
  of how many parts are left until image quality leaves its validated range.
- **Records** every rejected part: crop, heatmap, and a JSON record with the hashes of the
  model and the configuration that decided.

## Results

Laptop CPU (Apple M5). Every number comes from a generated report in
[docs/reports](docs/reports), and each report names the command that reproduces it.

### Anomaly model on MVTec AD `metal_nut`

| | published PatchCore | this implementation |
|---|---|---|
| image AUROC | 1.000 | **0.999** |
| pixel AUROC | 0.984 | **0.986** |

WideResNet-50-2, 10% coreset, same protocol as the paper
([report](docs/reports/anomaly_mvtec_metal_nut.md)).

AUROC ranks parts. A line needs a threshold, and that is where the two backbones differ:

| backbone | image AUROC | recall at the shipped threshold | good parts rejected | time per part, p50 |
|---|---|---|---|---|
| ResNet-18 | 0.996 | 98.4% | 18.8% | 19 ms |
| WideResNet-50-2 | 1.000 | 98.5% | 6.9% | 63 ms |

Threshold set on one half of the test images for 99% recall and judged on the other, mean of
200 random splits. On unseen parts both stay slightly below that target. Each evaluation half
has only 11 good and 48 defective parts: the intervals are wide, and the
report lists them. Time: FP32, 10% coreset, 4 threads
([benchmark](docs/reports/benchmark_mvtec_metal_nut.md)).

### A harder part: MVTec AD `screw`

Screws lie in any orientation, and their defects cover a much smaller share of the image
than those of `metal_nut`. The paper's figure is reproduced here as well (image AUROC 0.975, published 0.970,
[report](docs/reports/anomaly_mvtec_screw.md)), and the model is still not usable on a line:
at the shipped threshold, ResNet-18 rejects 60.4% of the good screws and
WideResNet-50-2 47.1%. A high AUROC does not make a part inspectable.

Two levers were measured. The first is the input size of the network, here with 256 pixels
per part from the simulated camera:

| backbone, input | image AUROC | false-positive rate at 95% recall | recall at the shipped threshold | good parts rejected | time per part, p50 |
|---|---|---|---|---|---|
| ResNet-18, 224 | 0.947 | 34.1% | 98.2% | 58.2% | 19 ms |
| ResNet-18, 384 | 0.970 | 19.5% | 98.2% | 42.6% | 55 ms |
| WideResNet-50-2, 224 | 0.934 | 34.1% | 98.2% | 59.5% | 75 ms |
| WideResNet-50-2, 384 | 0.974 | 9.8% | 98.2% | 42.0% | 202 ms |

The small backbone at 384 pixels ranks the parts better than the large one at 224 and is
faster. The second lever is the camera. Input size and threshold are now chosen on one half of
the parts and judged on the other:

| pixels per part | ResNet-18: good parts rejected (recall) | WideResNet-50-2: good parts rejected (recall) |
|---|---|---|
| 256 | 49.3% (98.2%) | 42.8% (98.1%) |
| 384 | 30.9% (98.3%) | 29.5% (97.7%) |
| 512 | 34.8% (98.7%) | 18.7% (98.0%) |
| original images, 1024 | 37.2% (98.4%) | 24.9% (98.6%) |

With more than 256 pixels per part fewer good parts are rejected, but the evidence is mixed. The
rule set before the study asked for a clear gain in ranking quality for both backbones, and
there is none: the AUROC interval excludes zero in 1 of
12 comparisons. The drop in false rejects was only examined afterwards. The
reference line therefore keeps its camera, and the better one is an option
(`configs/line.camera2x.yaml`). With ResNet-18 it runs live at 2560 x 1440 pixels and 30 frames
per second: 59 ms from trigger to acknowledged result at p95,
0 frames dropped. A real sensor with smaller pixels would also bring more
noise and motion blur, which the simulation leaves out.

None of these builds is ready for production. With 21 good screws per evaluation
half, the rates vary widely between splits. On `metal_nut`, neither lever makes a clear
difference in ranking quality (reports: input size [screw](docs/reports/input_size_mvtec_screw.md),
[metal_nut](docs/reports/input_size_mvtec_metal_nut.md); camera
[screw](docs/reports/camera_mvtec_screw.md),
[metal_nut](docs/reports/camera_mvtec_metal_nut.md)).

### The station

| | measured | target |
|---|---|---|
| Parts tracked in 3 scenarios, up to full drift | 600 of 600, 0 identity switches | all |
| Trigger to acknowledged result, p95 | 60 ms | 150 ms |
| Frame loop (detect, track, crop), p95 | 5.3 ms | 20 ms |
| Live run against the simulated PLC | 120 parts, 0 without a result, 0 frames dropped | none |

Reports: [tracking](docs/reports/tracking.md),
[complete station](docs/reports/station_synthetic_synthetic_disc.md). These runs use
generated parts, which are easy to classify. They measure the system, not the accuracy.

### What the measurements showed

- **A threshold from good parts alone works for one part and fails for the other.** Set just
  above the highest score of the held-out good parts, WideResNet-50-2 finds
  98.9% of the defective `metal_nut` parts and rejects 4.5% of
  the good ones; ResNet-18 finds 98.9% and rejects 13.6%. On
  `screw` the same rule finds only 64.7% and 57.1%.
  Without some defective parts there is no way to tell which case you are in
  ([metal_nut](docs/reports/anomaly_mvtec_metal_nut.md),
  [screw](docs/reports/anomaly_mvtec_screw.md)).
- **INT8 saves space, not time, on this CPU.** The quantised backbone is about four times
  smaller. With the best thread count for each precision, its speed is 0.93 to 1.16 times that of
  FP32. AUROC changes by at most 0.004
  ([benchmark](docs/reports/benchmark_mvtec_metal_nut.md)).
- **Lighting and focus fail differently.** On `metal_nut` with WideResNet-50-2 the shipped
  threshold holds from 0.6 to 1.2 times the nominal brightness, but only up to
  a blur of 0.75 px sigma. In every tested case the line starts to reject good parts;
  no additional defect gets through
  ([report](docs/reports/robustness_mvtec_metal_nut_wide_resnet50_2.md)).
- **The station notices a drifting lens before it costs good parts.** In a simulated run with
  growing blur, the first alert came 100 parts before the group of 50 in which the first
  good part was rejected. The same run without drift raised no alert
  ([report](docs/reports/station_synthetic_synthetic_disc.md)).
- **The trained detector is worth its cost only for foreign objects.** Contour detection
  finds every carrier on a clean belt in 1 ms. When sheets or tools touch the
  carriers, its recall falls to 0.65. A small CenterNet-style network, trained on
  simulated scenes, keeps 1.00 at 9 ms per frame
  ([report](docs/reports/detector_comparison.md)).

## Architecture

```mermaid
flowchart LR
    subgraph bench["Test bench (simulated)"]
        SIM["Conveyor simulator<br/>motion, jitter, defects, drift"]
        PLC["PLC<br/>OPC UA server, reject gate"]
    end

    SIM -->|frames| DET["Detector<br/>classical or trained"]
    DET --> TRK["Tracker<br/>Kalman + Hungarian IoU"]
    TRK --> TRG["Trigger and aligned crop"]
    TRG -->|part crop| EXT["extractor.onnx"]
    EXT --> SCR["scorer.onnx<br/>memory bank"]
    SCR --> DEC["Decision<br/>threshold, deadline"]

    DEC -->|OK / NOK / UNINSPECTED| CLI["PLC client<br/>handshake, heartbeat"]
    CLI <--> PLC
    DEC --> AUD["Audit log<br/>crop, heatmap, JSON"]
    DEC --> MON["Health monitor<br/>drift, image quality, NOK rate"]
    MON --> API["Status API"]
```

The frame loop never waits for the inspection. A worker thread scores the crop, and exactly
one result per part leaves the station: OK, NOK, or UNINSPECTED when the deadline of 500 ms
has passed. The reasoning behind the main choices is in the
[design document](docs/plans/2026-12-25-lineguard-cv-design.md) and the
[decision log](docs/DECISIONS.md).

## What is real and what is simulated

| Real, with tests | Simulated |
|---|---|
| Detection, tracking, anomaly model, ONNX export and runtime | Camera, belt, lighting drift, defocus |
| OPC UA communication, over the loopback interface | PLC program and reject gate |
| Fail-safe logic, audit log, monitoring, status API | Parts: generated, or MVTec AD images placed on the belt |

The simulator is the test bench. It provides ground truth for every part in every frame,
and it repeats faults that would be hard to schedule on a real line: a dying lamp, a
detector that misses a part, a PLC that disappears for a few seconds.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). No dataset is required; the ImageNet weights of the
backbone are downloaded once.

```bash
make setup
make demo        # generates parts, builds the model, writes artifacts/demo.mp4
make check       # lint, types, tests
```

Run the whole station, with the PLC in a second process:

```bash
uv run lineguard plc-mock
uv run lineguard run --bundle artifacts/bundles/synthetic \
    --plc opc.tcp://127.0.0.1:4840/lineguard --api --audit-dir artifacts/audit
curl http://127.0.0.1:8000/status
```

Or the edge container, which holds no PyTorch:

```bash
docker build -f docker/Dockerfile.edge -t lineguard-edge .
docker run --rm -v "$PWD/artifacts:/out" lineguard-edge
```

With [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) unpacked under
`data/mvtec`:

```bash
uv run lineguard evaluate --data data/mvtec --category metal_nut
uv run lineguard input-size --data data/mvtec --category screw
uv run lineguard camera-study --data data/mvtec --category screw
```

`uv run lineguard --help` lists the other commands: `bench`, `robustness`,
`station-report`, `detector-train` and more.

## Known limits

- **The evaluation set cannot prove 99% recall.** `metal_nut` has 22 good and 93 defective
  test images. Showing 99% recall with 95% confidence takes about 300 defective parts without
  a single miss. One good part more or less moves the false-reject rate by several points.
- **The threshold needs labelled defects**, although the model itself does not. Good parts
  alone can set it, but not show that it catches anything.
- **Two real products, one of them not solved.** The threshold, the input size and the drift
  limits belong to a product. The drift limits were measured on `metal_nut` and on generated
  parts only.
- **Images on a belt are not a camera on a belt.** MVTec parts are pasted into a simulated
  scene. Drift means uniform brightness and Gaussian blur. Glare, uneven light, motion blur and dirt
  on the lens are missing.
- **The trained detector learned from the simulator** and was tested on it. The comparison
  shows the trade-off between two methods, not accuracy on a real line.
- **OPC UA runs without encryption or user login.** A plant network needs both. The gate
  logic is also not a safety function in the sense of machine safety standards.
- **A laptop is not an industrial PC.** Latency has to be measured again on the target.

## Status

All milestones are implemented.

| # | Milestone | Evidence |
|---|---|---|
| M1 | Simulator | Same seed, same pixels: `tests/acceptance/test_m1.py` |
| M2 | Classical detection, tracking, trigger, crop | [Tracking](docs/reports/tracking.md) |
| M3 | PatchCore, calibration, evaluation | [metal_nut](docs/reports/anomaly_mvtec_metal_nut.md), [synthetic](docs/reports/anomaly_synthetic_synthetic_disc.md) |
| M4 | ONNX bundle, quantisation, streaming pipeline | [metal_nut](docs/reports/benchmark_mvtec_metal_nut.md), [synthetic](docs/reports/benchmark_synthetic_synthetic_disc.md) |
| M5 | PLC, fail-safe, audit, monitoring, API | [Station](docs/reports/station_synthetic_synthetic_disc.md), robustness: [ResNet-18](docs/reports/robustness_mvtec_metal_nut_resnet18.md), [WideResNet-50-2](docs/reports/robustness_mvtec_metal_nut_wide_resnet50_2.md), [synthetic](docs/reports/robustness_synthetic_synthetic_disc_resnet18.md) |
| M6 | Trained detector against the classical one | [Comparison](docs/reports/detector_comparison.md), training: [320 x 180](docs/reports/detector_training_320x180.md), [640 x 360](docs/reports/detector_training_640x360.md) |
| M7 | Edge container, demo | CI job `edge-container` |
| M8 | Second real part, input size | [screw](docs/reports/anomaly_mvtec_screw.md), input size: [screw](docs/reports/input_size_mvtec_screw.md), [metal_nut](docs/reports/input_size_mvtec_metal_nut.md) |
| M9 | Pixels per part | [screw](docs/reports/camera_mvtec_screw.md), [metal_nut](docs/reports/camera_mvtec_metal_nut.md) |

## Documents

| Document | Content |
|---|---|
| [Requirements](docs/requirements.md) | Reference scenario, requirements, quality targets |
| [Design](docs/plans/2026-12-25-lineguard-cv-design.md) | Architecture, algorithms, rejected alternatives, acceptance criteria |
| [Plan](docs/plans/lineguard-cv/overview.md) | Milestones and tasks |
| [Decision log](docs/DECISIONS.md) | Decisions taken after the design |
| [Journal](JOURNAL.md) | Progress log |

## Data and licence

- Code: MIT, see [LICENSE](LICENSE).
- MVTec AD is licensed CC BY-NC-SA 4.0 and is not distributed here. All images and videos in
  this repository are rendered from generated parts.
- PatchCore: Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022.
