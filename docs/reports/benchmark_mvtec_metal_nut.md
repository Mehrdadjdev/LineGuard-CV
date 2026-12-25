# Edge benchmark: mvtec / metal_nut

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard bench --data data/mvtec --category metal_nut --backbones resnet18 wide_resnet50_2 --parts 500 --live-parts 120 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0

CPU inference with ONNX Runtime on a laptop, not on an industrial PC. Belt, camera and
line are simulated. The bundles were built from 335 images sent down the simulated
belt (bank, threshold and evaluation as in the anomaly report).

## Inference latency per part (ms)

"extract" is preprocessing and backbone, "score" is the nearest-neighbour search and map.
Each row is 150 parts after 50 warm-up parts.

| backbone | precision | coreset | bank | threads | extract p50 | score p50 | total p50 | total p95 |
|---|---|---|---|---|---|---|---|---|
| resnet18 | fp32 | 1% | 1379 | 1 | 5.374 | 1.323 | 6.701 | 6.926 |
| resnet18 | fp32 | 1% | 1379 | 4 | 7.705 | 1.539 | 9.252 | 9.797 |
| resnet18 | fp32 | 10% | 13798 | 1 | 5.637 | 15.655 | 21.408 | 23.823 |
| resnet18 | fp32 | 10% | 13798 | 4 | 7.625 | 9.861 | 17.494 | 18.773 |
| resnet18 | int8 | 1% | 1379 | 1 | 8.326 | 1.278 | 9.599 | 10.563 |
| resnet18 | int8 | 1% | 1379 | 4 | 5.684 | 1.368 | 7.070 | 7.568 |
| resnet18 | int8 | 10% | 13798 | 1 | 9.136 | 15.212 | 24.464 | 26.125 |
| resnet18 | int8 | 10% | 13798 | 4 | 5.755 | 12.285 | 17.998 | 18.590 |
| wide_resnet50_2 | fp32 | 1% | 1379 | 1 | 26.590 | 3.255 | 29.864 | 33.527 |
| wide_resnet50_2 | fp32 | 1% | 1379 | 4 | 33.247 | 3.536 | 36.908 | 40.521 |
| wide_resnet50_2 | fp32 | 10% | 13798 | 1 | 30.727 | 53.231 | 84.297 | 109.837 |
| wide_resnet50_2 | fp32 | 10% | 13798 | 4 | 34.752 | 30.577 | 66.670 | 74.532 |
| wide_resnet50_2 | int8 | 1% | 1379 | 1 | 48.160 | 3.095 | 51.226 | 56.676 |
| wide_resnet50_2 | int8 | 1% | 1379 | 4 | 26.027 | 5.035 | 31.017 | 32.771 |
| wide_resnet50_2 | int8 | 10% | 13798 | 1 | 63.825 | 46.841 | 110.626 | 137.874 |
| wide_resnet50_2 | int8 | 10% | 13798 | 4 | 26.024 | 31.062 | 56.877 | 59.147 |

## INT8 against FP32

INT8 applies to the extractor only. Bank and threshold are rebuilt for it. A speed-up
below 1 means that INT8 is slower.

| backbone | coreset | threads | AUROC FP32 | AUROC INT8 | difference | extract FP32 (ms) | extract INT8 (ms) | speed-up | size FP32 / INT8 (MB) |
|---|---|---|---|---|---|---|---|---|---|
| resnet18 | 1% | 1 | 0.992 | 0.996 | +0.0039 | 5.374 | 8.326 | 0.65x | 11.2 / 2.9 |
| resnet18 | 1% | 4 | 0.992 | 0.996 | +0.0039 | 7.705 | 5.684 | 1.36x | 11.2 / 2.9 |
| resnet18 | 10% | 1 | 0.997 | 0.996 | -0.0010 | 5.637 | 9.136 | 0.62x | 11.2 / 2.9 |
| resnet18 | 10% | 4 | 0.997 | 0.996 | -0.0010 | 7.625 | 5.755 | 1.32x | 11.2 / 2.9 |
| wide_resnet50_2 | 1% | 1 | 0.996 | 0.997 | +0.0015 | 26.590 | 48.160 | 0.55x | 99.6 / 25.4 |
| wide_resnet50_2 | 1% | 4 | 0.996 | 0.997 | +0.0015 | 33.247 | 26.027 | 1.28x | 99.6 / 25.4 |
| wide_resnet50_2 | 10% | 1 | 0.998 | 0.998 | +0.0000 | 30.727 | 63.825 | 0.48x | 99.6 / 25.4 |
| wide_resnet50_2 | 10% | 4 | 0.998 | 0.998 | +0.0000 | 34.752 | 26.024 | 1.34x | 99.6 / 25.4 |

## Decisions at the shipped threshold (evaluation half)

| backbone | precision | coreset | recall | false-reject rate | F1 |
|---|---|---|---|---|---|
| resnet18 | fp32 | 1% | 1.000 | 0.545 | 0.941 |
| resnet18 | fp32 | 10% | 1.000 | 0.182 | 0.980 |
| resnet18 | int8 | 1% | 1.000 | 0.182 | 0.980 |
| resnet18 | int8 | 10% | 1.000 | 0.091 | 0.990 |
| wide_resnet50_2 | fp32 | 1% | 1.000 | 0.182 | 0.980 |
| wide_resnet50_2 | fp32 | 10% | 1.000 | 0.091 | 0.990 |
| wide_resnet50_2 | int8 | 1% | 1.000 | 0.091 | 0.990 |
| wide_resnet50_2 | int8 | 10% | 1.000 | 0.091 | 0.990 |

## Whole pipeline, stage by stage (ms)

resnet18, FP32, 10% coreset, automatic thread count,
inspection inline, 500 parts after 50 warm-up parts. Detect, track
and frame loop are per frame, the other stages per part.

| stage | n | p50 | p95 | p99 |
|---|---|---|---|---|
| detect | 15028 | 1.055 | 1.253 | 1.718 |
| track | 15028 | 0.080 | 0.119 | 0.234 |
| crop | 500 | 0.256 | 0.327 | 0.388 |
| frame_loop | 15028 | 1.141 | 1.429 | 1.963 |
| extract | 500 | 4.812 | 5.519 | 6.641 |
| score | 500 | 9.868 | 11.153 | 12.323 |
| publish | 500 | 0.017 | 0.020 | 0.022 |

Design target NFR-10, frame loop p95 at most 20 ms: met (1.4 ms).

## Real-time run (NFR-03)

120 parts at 60 parts per minute on the real clock, with the inspection in
its worker thread. The simulator renders its frames on the same CPU.

- Parts with a result: 120 of 120.
  UNINSPECTED: 0. Dropped frames: 0.
- NFR-03, every part gets a result and none is UNINSPECTED: met.
- Design target NFR-02, trigger to published result p95 at most 150 ms, without the PLC
  write: met (46.5 ms).
- Verdicts against ground truth: {'good_ok': 83, 'good_rejected': 27, 'defect_rejected': 10, 'defect_escaped': 0}.

| stage | n | p50 | p95 | p99 |
|---|---|---|---|---|
| detect | 3628 | 2.066 | 4.063 | 4.771 |
| track | 3628 | 0.249 | 0.382 | 0.459 |
| crop | 120 | 0.653 | 0.974 | 1.176 |
| frame_loop | 3628 | 2.341 | 4.485 | 5.236 |
| extract | 120 | 16.687 | 18.697 | 19.539 |
| score | 120 | 14.478 | 17.157 | 19.198 |
| publish | 120 | 0.016 | 0.026 | 0.028 |
| trigger_to_publish | 120 | 38.661 | 46.541 | 49.150 |
