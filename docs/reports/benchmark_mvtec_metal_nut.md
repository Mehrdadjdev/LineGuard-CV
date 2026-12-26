# Edge benchmark: mvtec / metal_nut

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard bench --data data/mvtec --category metal_nut --backbones resnet18 wide_resnet50_2 --parts 500 --live-parts 120 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

CPU inference with ONNX Runtime on a laptop, not on an industrial PC. Belt, camera and
line are simulated. The bundles were built from 335 images sent down the simulated
belt (bank, threshold and evaluation as in the anomaly report).

## Inference latency per part (ms)

"extract" is preprocessing and backbone, "score" is the nearest-neighbour search and map.
Each row is 150 parts after 50 warm-up parts, measured in
3 rounds in which all rows take turns.

| backbone | precision | coreset | bank | threads | extract p50 | score p50 | total p50 | total p95 |
|---|---|---|---|---|---|---|---|---|
| resnet18 | fp32 | 1% | 1379 | 1 | 5.890 | 1.430 | 7.271 | 8.317 |
| resnet18 | fp32 | 1% | 1379 | 4 | 6.673 | 1.210 | 7.936 | 9.223 |
| resnet18 | fp32 | 10% | 13798 | 1 | 5.489 | 16.162 | 21.711 | 26.889 |
| resnet18 | fp32 | 10% | 13798 | 4 | 7.870 | 10.682 | 18.532 | 21.771 |
| resnet18 | int8 | 1% | 1379 | 1 | 9.108 | 1.377 | 10.486 | 12.083 |
| resnet18 | int8 | 1% | 1379 | 4 | 5.065 | 1.239 | 6.328 | 7.219 |
| resnet18 | int8 | 10% | 13798 | 1 | 8.187 | 14.204 | 22.247 | 26.887 |
| resnet18 | int8 | 10% | 13798 | 4 | 5.719 | 11.114 | 17.468 | 18.570 |
| wide_resnet50_2 | fp32 | 1% | 1379 | 1 | 24.166 | 2.971 | 27.143 | 28.283 |
| wide_resnet50_2 | fp32 | 1% | 1379 | 4 | 31.066 | 3.458 | 34.716 | 40.988 |
| wide_resnet50_2 | fp32 | 10% | 13798 | 1 | 24.412 | 41.411 | 65.929 | 73.958 |
| wide_resnet50_2 | fp32 | 10% | 13798 | 4 | 31.521 | 31.811 | 63.004 | 70.001 |
| wide_resnet50_2 | int8 | 1% | 1379 | 1 | 44.343 | 2.888 | 47.231 | 48.986 |
| wide_resnet50_2 | int8 | 1% | 1379 | 4 | 25.913 | 5.006 | 30.824 | 35.177 |
| wide_resnet50_2 | int8 | 10% | 13798 | 1 | 46.100 | 38.538 | 84.454 | 96.654 |
| wide_resnet50_2 | int8 | 10% | 13798 | 4 | 23.135 | 29.754 | 53.018 | 59.177 |

## INT8 against FP32

INT8 applies to the extractor only. Bank and threshold are rebuilt for it. Each precision is
shown with the thread count that suits it best. In brackets: lowest and highest median of the
3 timing rounds. A speed-up below 1 means that INT8 is slower.

| backbone | coreset | AUROC FP32 | AUROC INT8 | difference | extract FP32 (ms) | extract INT8 (ms) | speed-up | size FP32 / INT8 (MB) |
|---|---|---|---|---|---|---|---|---|
| resnet18 | 1% | 0.992 | 0.996 | +0.0039 | 5.9 (5.4 to 6.0), 1 thread | 5.1 (4.9 to 5.3), 4 threads | 1.16x | 11.2 / 2.9 |
| resnet18 | 10% | 0.997 | 0.996 | -0.0010 | 5.5 (5.2 to 5.6), 1 thread | 5.7 (5.6 to 6.0), 4 threads | 0.96x | 11.2 / 2.9 |
| wide_resnet50_2 | 1% | 0.996 | 0.997 | +0.0015 | 24.2 (23.8 to 24.2), 1 thread | 25.9 (25.0 to 26.7), 4 threads | 0.93x | 99.6 / 25.4 |
| wide_resnet50_2 | 10% | 0.998 | 0.998 | +0.0000 | 24.4 (24.3 to 24.7), 1 thread | 23.1 (23.1 to 23.2), 4 threads | 1.06x | 99.6 / 25.4 |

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
| detect | 15028 | 0.881 | 1.019 | 1.636 |
| track | 15028 | 0.067 | 0.097 | 0.221 |
| crop | 500 | 0.216 | 0.257 | 0.306 |
| frame_loop | 15028 | 0.955 | 1.161 | 1.860 |
| extract | 500 | 4.211 | 4.708 | 5.137 |
| score | 500 | 9.237 | 10.493 | 11.023 |
| publish | 500 | 0.011 | 0.018 | 0.023 |

Design target NFR-10, frame loop p95 at most 20 ms: met (1.2 ms).

## Real-time run (NFR-03)

120 parts at 60 parts per minute on the real clock, with the inspection in
its worker thread. The simulator renders its frames on the same CPU.

- Parts with a result: 120 of 120.
  UNINSPECTED: 0. Dropped frames: 0.
- NFR-03, every part gets a result and none is UNINSPECTED: met.
- Design target NFR-02, trigger to published result p95 at most 150 ms, without the PLC
  write: met (47.6 ms).
- Verdicts against ground truth: {'good_ok': 91, 'good_rejected': 19, 'defect_rejected': 10, 'defect_escaped': 0}. These parts show
  11 different good and 10
  different defective parts from the evaluation half, so this line tests the system. The
  accuracy is in the table above.

| stage | n | p50 | p95 | p99 |
|---|---|---|---|---|
| detect | 3628 | 2.510 | 4.832 | 5.168 |
| track | 3628 | 0.289 | 0.471 | 0.540 |
| crop | 120 | 0.763 | 1.008 | 1.040 |
| frame_loop | 3628 | 2.839 | 5.366 | 5.968 |
| extract | 120 | 16.435 | 17.521 | 18.575 |
| score | 120 | 14.074 | 17.344 | 19.431 |
| publish | 120 | 0.015 | 0.023 | 0.025 |
| trigger_to_publish | 120 | 42.278 | 47.597 | 50.215 |
