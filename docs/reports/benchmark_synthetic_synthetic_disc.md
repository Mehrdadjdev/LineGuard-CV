# Edge benchmark: synthetic / synthetic_disc

> Generated file, do not edit. Data source: **synthetic**.
> Command: `lineguard bench --data data/synthetic --category synthetic_disc --backbones resnet18 wide_resnet50_2 --parts 500 --live-parts 120 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0

CPU inference with ONNX Runtime on a laptop, not on an industrial PC. Belt, camera and
line are simulated. The bundles were built from 340 images sent down the simulated
belt (bank, threshold and evaluation as in the anomaly report).

## Inference latency per part (ms)

"extract" is preprocessing and backbone, "score" is the nearest-neighbour search and map.
Each row is 150 parts after 50 warm-up parts.

| backbone | precision | coreset | bank | threads | extract p50 | score p50 | total p50 | total p95 |
|---|---|---|---|---|---|---|---|---|
| resnet18 | fp32 | 1% | 1254 | 1 | 6.879 | 1.573 | 8.462 | 9.207 |
| resnet18 | fp32 | 1% | 1254 | 4 | 9.287 | 1.462 | 10.786 | 11.578 |
| resnet18 | fp32 | 10% | 12544 | 1 | 6.486 | 19.918 | 26.358 | 31.490 |
| resnet18 | fp32 | 10% | 12544 | 4 | 9.421 | 10.611 | 20.274 | 22.270 |
| resnet18 | int8 | 1% | 1254 | 1 | 11.571 | 1.679 | 13.238 | 15.311 |
| resnet18 | int8 | 1% | 1254 | 4 | 5.927 | 1.610 | 7.621 | 10.394 |
| resnet18 | int8 | 10% | 12544 | 1 | 11.398 | 17.962 | 29.665 | 33.944 |
| resnet18 | int8 | 10% | 12544 | 4 | 5.770 | 10.894 | 16.646 | 18.892 |
| wide_resnet50_2 | fp32 | 1% | 1254 | 1 | 37.271 | 4.226 | 41.501 | 42.368 |
| wide_resnet50_2 | fp32 | 1% | 1254 | 4 | 45.825 | 4.642 | 50.917 | 57.014 |
| wide_resnet50_2 | fp32 | 10% | 12544 | 1 | 33.249 | 51.656 | 84.713 | 101.157 |
| wide_resnet50_2 | fp32 | 10% | 12544 | 4 | 43.065 | 36.464 | 78.996 | 91.657 |
| wide_resnet50_2 | int8 | 1% | 1254 | 1 | 71.503 | 4.176 | 75.696 | 76.542 |
| wide_resnet50_2 | int8 | 1% | 1254 | 4 | 26.713 | 4.152 | 30.888 | 33.959 |
| wide_resnet50_2 | int8 | 10% | 12544 | 1 | 63.367 | 41.380 | 104.591 | 114.781 |
| wide_resnet50_2 | int8 | 10% | 12544 | 4 | 23.437 | 37.280 | 61.148 | 69.037 |

## INT8 against FP32

INT8 applies to the extractor only. Bank and threshold are rebuilt for it. A speed-up
below 1 means that INT8 is slower.

| backbone | coreset | threads | AUROC FP32 | AUROC INT8 | difference | extract FP32 (ms) | extract INT8 (ms) | speed-up | size FP32 / INT8 (MB) |
|---|---|---|---|---|---|---|---|---|---|
| resnet18 | 1% | 1 | 1.000 | 1.000 | +0.0000 | 6.879 | 11.571 | 0.59x | 11.2 / 2.9 |
| resnet18 | 1% | 4 | 1.000 | 1.000 | +0.0000 | 9.287 | 5.927 | 1.57x | 11.2 / 2.9 |
| resnet18 | 10% | 1 | 1.000 | 1.000 | +0.0000 | 6.486 | 11.398 | 0.57x | 11.2 / 2.9 |
| resnet18 | 10% | 4 | 1.000 | 1.000 | +0.0000 | 9.421 | 5.770 | 1.63x | 11.2 / 2.9 |
| wide_resnet50_2 | 1% | 1 | 1.000 | 1.000 | +0.0000 | 37.271 | 71.503 | 0.52x | 99.6 / 25.4 |
| wide_resnet50_2 | 1% | 4 | 1.000 | 1.000 | +0.0000 | 45.825 | 26.713 | 1.72x | 99.6 / 25.4 |
| wide_resnet50_2 | 10% | 1 | 1.000 | 1.000 | +0.0000 | 33.249 | 63.367 | 0.52x | 99.6 / 25.4 |
| wide_resnet50_2 | 10% | 4 | 1.000 | 1.000 | +0.0000 | 43.065 | 23.437 | 1.84x | 99.6 / 25.4 |

## Decisions at the shipped threshold (evaluation half)

| backbone | precision | coreset | recall | false-reject rate | F1 |
|---|---|---|---|---|---|
| resnet18 | fp32 | 1% | 1.000 | 0.000 | 1.000 |
| resnet18 | fp32 | 10% | 1.000 | 0.000 | 1.000 |
| resnet18 | int8 | 1% | 1.000 | 0.000 | 1.000 |
| resnet18 | int8 | 10% | 1.000 | 0.000 | 1.000 |
| wide_resnet50_2 | fp32 | 1% | 1.000 | 0.000 | 1.000 |
| wide_resnet50_2 | fp32 | 10% | 1.000 | 0.000 | 1.000 |
| wide_resnet50_2 | int8 | 1% | 1.000 | 0.000 | 1.000 |
| wide_resnet50_2 | int8 | 10% | 1.000 | 0.000 | 1.000 |

## Whole pipeline, stage by stage (ms)

resnet18, FP32, 10% coreset, automatic thread count,
inspection inline, 500 parts after 50 warm-up parts. Detect, track
and frame loop are per frame, the other stages per part.

| stage | n | p50 | p95 | p99 |
|---|---|---|---|---|
| detect | 15028 | 1.229 | 1.448 | 1.741 |
| track | 15028 | 0.103 | 0.153 | 0.254 |
| crop | 500 | 0.306 | 0.425 | 0.444 |
| frame_loop | 15028 | 1.335 | 1.679 | 2.016 |
| extract | 500 | 6.811 | 8.793 | 11.415 |
| score | 500 | 9.800 | 11.865 | 13.461 |
| publish | 500 | 0.018 | 0.021 | 0.029 |

Design target NFR-10, frame loop p95 at most 20 ms: met (1.7 ms).

## Real-time run (NFR-03)

120 parts at 60 parts per minute on the real clock, with the inspection in
its worker thread. The simulator renders its frames on the same CPU.

- Parts with a result: 120 of 120.
  UNINSPECTED: 0. Dropped frames: 0.
- NFR-03, every part gets a result and none is UNINSPECTED: met.
- Design target NFR-02, trigger to published result p95 at most 150 ms, without the PLC
  write: met (44.7 ms).
- Verdicts against ground truth: {'good_ok': 110, 'good_rejected': 0, 'defect_rejected': 10, 'defect_escaped': 0}.

| stage | n | p50 | p95 | p99 |
|---|---|---|---|---|
| detect | 3628 | 1.851 | 2.632 | 3.329 |
| track | 3628 | 0.222 | 0.324 | 0.401 |
| crop | 120 | 0.584 | 0.932 | 1.161 |
| frame_loop | 3628 | 2.099 | 3.050 | 3.851 |
| extract | 120 | 15.798 | 19.674 | 21.397 |
| score | 120 | 12.672 | 15.306 | 16.620 |
| publish | 120 | 0.015 | 0.020 | 0.032 |
| trigger_to_publish | 120 | 36.235 | 44.707 | 46.361 |
