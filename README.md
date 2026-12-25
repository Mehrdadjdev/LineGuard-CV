# LineGuard-CV

Real-time industrial visual inspection, end to end: conveyor video in, OK / NOK signal to
the PLC out, with the anomaly model, the edge runtime, the health monitoring and the audit
trail in between.

> **Status: design complete, implementation starting.** No results are reported yet.
> Numbers appear in this README only when a command in this repository can regenerate them.

## What it will do

A camera watches metal parts moving on a conveyor. For every part the station must decide,
within a fixed time, whether the part is good, and tell the line controller so that a
reject gate can remove bad parts.

- **Detect and track** each part on the belt and trigger exactly one inspection per part.
- **Inspect** with an unsupervised anomaly model (PatchCore) built from good parts only.
  No defect samples are needed to build it.
- **Run at the edge** through ONNX Runtime, without PyTorch installed, with measured
  latency per pipeline stage.
- **Talk to the PLC** over OPC UA with a result handshake, two-way heartbeat and fail-safe
  behaviour: a part that cannot be judged in time is rejected, never silently passed.
- **Monitor its own health**: anomaly-score drift, image brightness and sharpness, NOK-rate
  trend, and an estimate of how long until image quality leaves its validated range.
- **Keep an audit trail**: for every rejected part, the crop, the defect heatmap and a
  JSON record that names the exact model and configuration.

## What is real and what is simulated

This is the planned split. Nothing in this table is implemented yet; the roadmap below
shows progress.

| Part of the system | Planned as |
|---|---|
| Detection, tracking, anomaly model, ONNX export, runtime pipeline, monitoring, audit log | Real implementations with tests |
| OPC UA communication | Real protocol, through `asyncua` |
| Camera, conveyor, lighting drift, defocus | Simulated by the test bench in `lineguard.simulator` |
| PLC logic and reject gate | Simulated (mock OPC UA server with a shift register) |
| Parts | MVTec AD images, or generated synthetic parts when the dataset is absent |

The simulator is the project's test bench. It is how faults such as lighting decay, blur or
a PLC outage will be injected repeatably.

## Architecture

```mermaid
flowchart LR
    subgraph bench["Test bench (simulated)"]
        SIM["Conveyor simulator<br/>motion, jitter, defects, drift"]
        PLC["Mock PLC<br/>OPC UA server, reject gate"]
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

## Roadmap

| # | Milestone | Status |
|---|---|---|
| M1 | Foundation and simulator (test bench) | Planned |
| M2 | Classical detection, tracking, trigger, aligned crop | Planned |
| M3 | PatchCore anomaly model, threshold calibration, evaluation | Planned |
| M4 | ONNX bundle, parity tests, quantization, latency benchmark, streaming pipeline | Planned |
| M5 | PLC integration, fail-safe, audit log, health monitoring, status API | Planned |
| M6 | Trained part detector, compared with the classical baseline | Planned |
| M7 | Edge container, demo, results | Planned |

## Documents

| Document | Content |
|---|---|
| [Requirements](docs/requirements.md) | Reference scenario, functional and non-functional requirements, quality targets |
| [Design](docs/plans/2026-12-25-lineguard-cv-design.md) | Architecture, algorithms, decisions with rejected alternatives, acceptance criteria, risks |
| [Plan](docs/plans/lineguard-cv/overview.md) | Milestones and tasks |
| [Decision log](docs/DECISIONS.md) | Decisions taken after the design was approved |
| [Journal](JOURNAL.md) | Progress log |

## Data and licence

- Code: MIT, see [LICENSE](LICENSE).
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) is licensed
  CC BY-NC-SA 4.0 and is not distributed with this repository. Images and videos committed
  here are rendered from generated synthetic parts.
