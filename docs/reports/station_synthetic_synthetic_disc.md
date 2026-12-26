# Complete station: synthetic / synthetic_disc

> Generated file, do not edit. Data source: **synthetic**.
> Command: `lineguard build --data data/synthetic --category synthetic_disc --out artifacts/bundles/synthetic --backbone resnet18 --ratio 0.1 --precision fp32 --calibration recall_target --seed 0 && lineguard station-report --bundle artifacts/bundles/synthetic --data data/synthetic` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

Camera, belt, PLC and reject gate are simulated. The OPC UA communication is real, over
the loopback interface.

## Live run with the simulated PLC

120 parts at 60 parts per minute.

- At the reject gate: {'good_passed': 110, 'good_rejected': 0, 'defect_rejected': 10, 'defect_escaped': 0}.
- Results acknowledged by the PLC: 120.
  UNINSPECTED: 0. Rejected without a result:
  0. Dropped frames: 0.
- Design target NFR-02, trigger to acknowledged result p95 at most 150 ms: met
  (at most 61.8 ms, the sum of the two p95 values).

| step (ms) | p50 | p95 | p99 |
|---|---|---|---|
| trigger to decision | 33.296 | 45.789 | 46.540 |
| decision to PLC acknowledgement | 9.868 | 16.053 | 17.652 |

## Slow drift, seen by the health monitoring

700 parts per scenario in simulated time. Drift starts at part
150 and grows for 500 parts.
Windows of 50 parts (the default is 200) keep the runs short;
the first window is the commissioning reference. Brightness and sharpness are relative to it. True gain and blur are
those at the end of the window.

### Lamp ageing

- Window 5, CRITICAL: brightness at 0.90 of commissioning (11.0 s).
- Window 6, CRITICAL: scores of good parts moved: p 9.7e-04, PSI 0.61.
- Window 6, WARNING: brightness leaves its validated range in about 96 parts.

| window | true gain | true blur | brightness | sharpness | good parts rejected | defects escaped |
|---|---|---|---|---|---|---|
| 0 | 1.00 | 0.00 | 1.00 | 1.00 | 0 / 46 | 0 / 4 |
| 1 | 1.00 | 0.00 | 1.00 | 1.09 | 0 / 46 | 0 / 4 |
| 2 | 1.00 | 0.00 | 1.00 | 1.10 | 0 / 45 | 0 / 5 |
| 3 | 0.96 | 0.00 | 0.98 | 1.13 | 0 / 45 | 0 / 5 |
| 4 | 0.92 | 0.00 | 0.93 | 1.34 | 0 / 44 | 0 / 6 |
| 5 | 0.88 | 0.00 | 0.90 | 1.21 | 0 / 46 | 0 / 4 |
| 6 | 0.84 | 0.00 | 0.87 | 1.22 | 0 / 46 | 0 / 4 |
| 7 | 0.80 | 0.00 | 0.82 | 1.03 | 0 / 44 | 0 / 6 |
| 8 | 0.76 | 0.00 | 0.78 | 0.98 | 0 / 47 | 0 / 3 |
| 9 | 0.72 | 0.00 | 0.74 | 1.17 | 0 / 43 | 0 / 7 |
| 10 | 0.68 | 0.00 | 0.70 | 1.21 | 0 / 46 | 0 / 4 |
| 11 | 0.64 | 0.00 | 0.66 | 1.30 | 0 / 40 | 0 / 10 |
| 12 | 0.60 | 0.00 | 0.62 | 1.29 | 0 / 45 | 0 / 5 |
| 13 | 0.60 | 0.00 | 0.60 | 1.16 | 0 / 47 | 0 / 3 |

### Lens out of focus

- Window 5, CRITICAL: scores of good parts moved: p 4.5e-03, PSI 0.44.
- Window 9, CRITICAL: scores of good parts moved: p 2.0e-19, PSI 3.20.
- Window 9, WARNING: sharpness leaves its validated range in about 195 parts.
- Window 11, WARNING: sharpness at 0.64 of commissioning (3.7 s).
- Window 12, WARNING: NOK rate 66.0%, limit 22.1%.
- Window 13, CRITICAL: NOK rate 98.0%, limit 22.1%.

| window | true gain | true blur | brightness | sharpness | good parts rejected | defects escaped |
|---|---|---|---|---|---|---|
| 0 | 1.00 | 0.00 | 1.00 | 1.00 | 0 / 46 | 0 / 4 |
| 1 | 1.00 | 0.00 | 1.00 | 1.09 | 0 / 46 | 0 / 4 |
| 2 | 1.00 | 0.00 | 1.00 | 1.10 | 0 / 45 | 0 / 5 |
| 3 | 1.00 | 0.15 | 1.00 | 1.11 | 0 / 45 | 0 / 5 |
| 4 | 1.00 | 0.30 | 0.99 | 1.33 | 0 / 44 | 0 / 6 |
| 5 | 1.00 | 0.45 | 1.00 | 1.17 | 0 / 46 | 0 / 4 |
| 6 | 1.00 | 0.60 | 1.01 | 1.10 | 0 / 46 | 0 / 4 |
| 7 | 1.00 | 0.75 | 1.00 | 0.94 | 0 / 44 | 0 / 6 |
| 8 | 1.00 | 0.90 | 1.00 | 0.85 | 0 / 47 | 0 / 3 |
| 9 | 1.00 | 1.05 | 1.01 | 0.81 | 0 / 43 | 0 / 7 |
| 10 | 1.00 | 1.20 | 1.01 | 0.70 | 0 / 46 | 0 / 4 |
| 11 | 1.00 | 1.35 | 1.00 | 0.64 | 3 / 40 | 0 / 10 |
| 12 | 1.00 | 1.50 | 1.01 | 0.54 | 28 / 45 | 0 / 5 |
| 13 | 1.00 | 1.50 | 1.01 | 0.50 | 46 / 47 | 0 / 3 |

### No drift

- Window 5, CRITICAL: scores of good parts moved: p 3.4e-04, PSI 0.83.
- Window 7, WARNING: scores of good parts moved: p 3.2e-03, PSI 0.25.
- Window 11, CRITICAL: scores of good parts moved: p 6.8e-03, PSI 0.39.

| window | true gain | true blur | brightness | sharpness | good parts rejected | defects escaped |
|---|---|---|---|---|---|---|
| 0 | 1.00 | 0.00 | 1.00 | 1.00 | 0 / 46 | 0 / 4 |
| 1 | 1.00 | 0.00 | 1.00 | 1.09 | 0 / 46 | 0 / 4 |
| 2 | 1.00 | 0.00 | 1.00 | 1.10 | 0 / 45 | 0 / 5 |
| 3 | 1.00 | 0.00 | 1.00 | 1.11 | 0 / 45 | 0 / 5 |
| 4 | 1.00 | 0.00 | 0.99 | 1.32 | 0 / 44 | 0 / 6 |
| 5 | 1.00 | 0.00 | 1.00 | 1.19 | 0 / 46 | 0 / 4 |
| 6 | 1.00 | 0.00 | 1.01 | 1.19 | 0 / 46 | 0 / 4 |
| 7 | 1.00 | 0.00 | 1.00 | 0.97 | 0 / 44 | 0 / 6 |
| 8 | 1.00 | 0.00 | 0.99 | 0.93 | 0 / 47 | 0 / 3 |
| 9 | 1.00 | 0.00 | 1.00 | 1.10 | 0 / 43 | 0 / 7 |
| 10 | 1.00 | 0.00 | 1.00 | 1.13 | 0 / 46 | 0 / 4 |
| 11 | 1.00 | 0.00 | 1.00 | 1.21 | 0 / 40 | 0 / 10 |
| 12 | 1.00 | 0.00 | 1.01 | 1.14 | 0 / 45 | 0 / 5 |
| 13 | 1.00 | 0.00 | 1.00 | 1.02 | 0 / 47 | 0 / 3 |
