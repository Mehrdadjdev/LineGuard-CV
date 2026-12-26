# Detection and tracking against simulator ground truth

> Generated file, do not edit. Data source: **synthetic**.
> Command: `lineguard track-eval --parts 200 --seed 0 --out docs/reports` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

## Tracking quality

| scenario | parts | triggered | ids correct | identity switches | quad IoU median | quad IoU min | max angle error (deg) |
|---|---|---|---|---|---|---|---|
| nominal | 200 | 200 | yes | 0 | 0.997 | 0.992 | 0.278 |
| full_drift | 200 | 200 | yes | 0 | 0.983 | 0.974 | 0.250 |
| max_jitter | 200 | 200 | yes | 0 | 0.997 | 0.992 | 0.224 |

Scenarios: `full_drift` ramps to 60% brightness and a blur of 3 px over the first half; `max_jitter` adds 2 px camera shake, 20 px lateral and 10 degree rotation offsets.

## Latency per 1280 x 720 frame

| stage | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|
| detect | 1.436 | 2.325 | 2.461 |
| track | 0.117 | 0.190 | 0.229 |
| frame_loop | 1.569 | 2.521 | 2.697 |
