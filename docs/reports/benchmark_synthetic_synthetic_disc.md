# Edge benchmark: synthetic / synthetic_disc

> Generated file, do not edit. Data source: **synthetic**.
> Command: `lineguard bench --data data/synthetic --category synthetic_disc --backbones resnet18 wide_resnet50_2 --parts 500 --live-parts 120 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

CPU inference with ONNX Runtime on a laptop, not on an industrial PC. Belt, camera and
line are simulated. The bundles were built from 340 images sent down the simulated
belt (bank, threshold and evaluation as in the anomaly report).

## Inference latency per part (ms)

"extract" is preprocessing and backbone, "score" is the nearest-neighbour search and map.
Each row is 150 parts after 50 warm-up parts, measured in
3 rounds in which all rows take turns.

| backbone | precision | coreset | bank | threads | extract p50 | score p50 | total p50 | total p95 |
|---|---|---|---|---|---|---|---|---|
| resnet18 | fp32 | 1% | 1254 | 1 | 5.444 | 1.233 | 6.676 | 7.364 |
| resnet18 | fp32 | 1% | 1254 | 4 | 5.144 | 0.935 | 6.081 | 6.324 |
| resnet18 | fp32 | 10% | 12544 | 1 | 5.050 | 12.797 | 17.828 | 24.938 |
| resnet18 | fp32 | 10% | 12544 | 4 | 5.188 | 7.080 | 12.250 | 14.759 |
| resnet18 | int8 | 1% | 1254 | 1 | 8.312 | 1.178 | 9.497 | 10.408 |
| resnet18 | int8 | 1% | 1254 | 4 | 3.866 | 1.019 | 4.896 | 5.660 |
| resnet18 | int8 | 10% | 12544 | 1 | 7.508 | 12.396 | 19.860 | 28.377 |
| resnet18 | int8 | 10% | 12544 | 4 | 3.883 | 7.492 | 11.351 | 12.469 |
| wide_resnet50_2 | fp32 | 1% | 1254 | 1 | 22.098 | 2.570 | 24.766 | 25.924 |
| wide_resnet50_2 | fp32 | 1% | 1254 | 4 | 25.645 | 2.923 | 28.553 | 31.319 |
| wide_resnet50_2 | fp32 | 10% | 12544 | 1 | 22.281 | 33.470 | 55.893 | 57.353 |
| wide_resnet50_2 | fp32 | 10% | 12544 | 4 | 25.616 | 23.612 | 48.837 | 52.272 |
| wide_resnet50_2 | int8 | 1% | 1254 | 1 | 44.429 | 2.637 | 47.059 | 48.201 |
| wide_resnet50_2 | int8 | 1% | 1254 | 4 | 17.166 | 2.610 | 19.884 | 20.645 |
| wide_resnet50_2 | int8 | 10% | 12544 | 1 | 44.069 | 33.216 | 77.329 | 79.148 |
| wide_resnet50_2 | int8 | 10% | 12544 | 4 | 16.078 | 23.971 | 40.020 | 41.496 |

## INT8 against FP32

INT8 applies to the extractor only. Bank and threshold are rebuilt for it. Each precision is
shown with the thread count that suits it best. In brackets: lowest and highest median of the
3 timing rounds. A speed-up below 1 means that INT8 is slower.

| backbone | coreset | AUROC FP32 | AUROC INT8 | difference | extract FP32 (ms) | extract INT8 (ms) | speed-up | size FP32 / INT8 (MB) |
|---|---|---|---|---|---|---|---|---|
| resnet18 | 1% | 1.000 | 1.000 | +0.0000 | 5.1 (5.0 to 5.2), 4 threads | 3.9 (3.9 to 3.9), 4 threads | 1.33x | 11.2 / 2.9 |
| resnet18 | 10% | 1.000 | 1.000 | +0.0000 | 5.0 (5.0 to 5.1), 1 thread | 3.9 (3.6 to 4.5), 4 threads | 1.30x | 11.2 / 2.9 |
| wide_resnet50_2 | 1% | 1.000 | 1.000 | +0.0000 | 22.1 (22.1 to 22.2), 1 thread | 17.2 (17.1 to 17.2), 4 threads | 1.29x | 99.6 / 25.4 |
| wide_resnet50_2 | 10% | 1.000 | 1.000 | +0.0000 | 22.3 (22.1 to 22.9), 1 thread | 16.1 (16.0 to 16.1), 4 threads | 1.39x | 99.6 / 25.4 |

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
| detect | 15028 | 0.834 | 0.914 | 1.576 |
| track | 15028 | 0.064 | 0.091 | 0.219 |
| crop | 500 | 0.214 | 0.285 | 0.305 |
| frame_loop | 15028 | 0.903 | 1.107 | 1.808 |
| extract | 500 | 4.201 | 4.360 | 5.135 |
| score | 500 | 8.364 | 9.689 | 10.015 |
| publish | 500 | 0.010 | 0.017 | 0.023 |

Design target NFR-10, frame loop p95 at most 20 ms: met (1.1 ms).

## Real-time run (NFR-03)

120 parts at 60 parts per minute on the real clock, with the inspection in
its worker thread. The simulator renders its frames on the same CPU.

- Parts with a result: 120 of 120.
  UNINSPECTED: 0. Dropped frames: 0.
- NFR-03, every part gets a result and none is UNINSPECTED: met.
- Design target NFR-02, trigger to published result p95 at most 150 ms, without the PLC
  write: met (47.3 ms).
- Verdicts against ground truth: {'good_ok': 110, 'good_rejected': 0, 'defect_rejected': 10, 'defect_escaped': 0}. These parts show
  110 different good and 10
  different defective parts from the evaluation half, so this line tests the system. The
  accuracy is in the table above.

| stage | n | p50 | p95 | p99 |
|---|---|---|---|---|
| detect | 3628 | 2.651 | 4.580 | 4.796 |
| track | 3628 | 0.319 | 0.447 | 0.497 |
| crop | 120 | 0.745 | 0.987 | 1.051 |
| frame_loop | 3628 | 3.022 | 5.080 | 5.558 |
| extract | 120 | 16.542 | 18.068 | 18.861 |
| score | 120 | 13.502 | 17.322 | 18.949 |
| publish | 120 | 0.014 | 0.023 | 0.025 |
| trigger_to_publish | 120 | 42.192 | 47.276 | 47.799 |
