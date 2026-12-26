# Pixels per part: mvtec / screw

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard camera-study --data data/mvtec --category screw --backbones resnet18 wide_resnet50_2 --sizes 224 320 384 --scales 1 1.5 2 --max-bank 20000 --live-parts 120 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

The simulated camera gets more pixels for the same field of view, belt speed and part rate.
Everything else is the procedure of the input size study: complete bundles from belt crops
(10% coreset, at most 20000 entries), run with ONNX Runtime, threshold
set for 99% recall on one half of the test set and judged on the other half
(21 good, 59 defective): mean of
200 random splits and, in brackets, the range of the middle 80% of them.

| camera scale | frame | pixels per part | enlarged for the inputs |
|---|---|---|---|
| 1 | 1280 x 720 | 256 | 320, 384 |
| 1.5 | 1920 x 1080 | 384 | 384 |
| 2 | 2560 x 1440 | 512 | none |

"Enlarged" means that the camera shows the part with fewer pixels than the network input needs.

**Not simulated:** a real sensor with more pixels on the same area collects less light per
pixel, and the same motion covers more pixels. Noise per pixel is equal here and there is no
motion blur, so the results are an upper limit for the benefit.

## Accuracy

| backbone | pixels per part | input | image AUROC | 95% interval | FPR at 95% recall | recall (middle 80%) | false-reject rate (middle 80%) |
|---|---|---|---|---|---|---|---|
| resnet18 | 256 | 224 | 0.947 | [0.912, 0.977] | 0.341 | 0.982 (0.949 to 1.000) | 0.582 (0.429 to 0.714) |
| resnet18 | 256 | 320 | 0.972 | [0.949, 0.991] | 0.195 | 0.983 (0.966 to 1.000) | 0.545 (0.238 to 0.857) |
| resnet18 | 256 | 384 | 0.970 | [0.941, 0.992] | 0.195 | 0.982 (0.966 to 1.000) | 0.426 (0.238 to 0.619) |
| resnet18 | 384 | 224 | 0.934 | [0.893, 0.969] | 0.415 | 0.983 (0.949 to 1.000) | 0.582 (0.381 to 0.762) |
| resnet18 | 384 | 320 | 0.969 | [0.944, 0.990] | 0.146 | 0.986 (0.949 to 1.000) | 0.396 (0.238 to 0.524) |
| resnet18 | 384 | 384 | 0.976 | [0.950, 0.997] | 0.073 | 0.983 (0.949 to 1.000) | 0.280 (0.143 to 0.429) |
| resnet18 | 512 | 224 | 0.939 | [0.900, 0.971] | 0.390 | 0.988 (0.983 to 1.000) | 0.497 (0.381 to 0.619) |
| resnet18 | 512 | 320 | 0.976 | [0.954, 0.993] | 0.146 | 0.988 (0.983 to 1.000) | 0.332 (0.143 to 0.571) |
| resnet18 | 512 | 384 | 0.963 | [0.927, 0.993] | 0.171 | 0.983 (0.949 to 1.000) | 0.456 (0.143 to 0.762) |
| wide_resnet50_2 | 256 | 224 | 0.934 | [0.889, 0.969] | 0.341 | 0.982 (0.949 to 1.000) | 0.595 (0.476 to 0.714) |
| wide_resnet50_2 | 256 | 320 | 0.961 | [0.932, 0.987] | 0.244 | 0.983 (0.966 to 1.000) | 0.538 (0.286 to 0.762) |
| wide_resnet50_2 | 256 | 384 | 0.974 | [0.949, 0.994] | 0.098 | 0.982 (0.949 to 1.000) | 0.420 (0.095 to 0.667) |
| wide_resnet50_2 | 384 | 224 | 0.944 | [0.906, 0.973] | 0.390 | 0.984 (0.964 to 1.000) | 0.559 (0.381 to 0.667) |
| wide_resnet50_2 | 384 | 320 | 0.977 | [0.952, 0.995] | 0.098 | 0.982 (0.949 to 1.000) | 0.407 (0.143 to 0.619) |
| wide_resnet50_2 | 384 | 384 | 0.978 | [0.950, 0.997] | 0.098 | 0.983 (0.949 to 1.000) | 0.285 (0.095 to 0.476) |
| wide_resnet50_2 | 512 | 224 | 0.942 | [0.900, 0.973] | 0.415 | 0.983 (0.949 to 1.000) | 0.567 (0.381 to 0.714) |
| wide_resnet50_2 | 512 | 320 | 0.971 | [0.945, 0.993] | 0.098 | 0.981 (0.949 to 1.000) | 0.445 (0.190 to 0.714) |
| wide_resnet50_2 | 512 | 384 | 0.980 | [0.952, 0.999] | 0.073 | 0.986 (0.949 to 1.000) | 0.178 (0.095 to 0.286) |

## Change against 256 pixels per part

Same network input, same parts. The intervals come from resampling the 160
test parts (41 good) in pairs. "Clear" names the figures whose interval excludes zero:
1 of 12 rows have one. The intervals are not corrected for the number
of rows.

| backbone | pixels per part | input | AUROC change | 95% interval | FPR at 95% recall, change | 95% interval | clear |
|---|---|---|---|---|---|---|---|
| resnet18 | 384 | 224 | -0.013 | [-0.036, +0.005] | +0.073 | [-0.098, +0.220] | no |
| resnet18 | 384 | 320 | -0.003 | [-0.019, +0.013] | -0.049 | [-0.171, +0.146] | no |
| resnet18 | 384 | 384 | +0.006 | [-0.005, +0.018] | -0.122 | [-0.293, +0.073] | no |
| resnet18 | 512 | 224 | -0.008 | [-0.031, +0.014] | +0.049 | [-0.098, +0.195] | no |
| resnet18 | 512 | 320 | +0.004 | [-0.009, +0.019] | -0.049 | [-0.220, +0.098] | no |
| resnet18 | 512 | 384 | -0.006 | [-0.023, +0.009] | -0.024 | [-0.220, +0.122] | no |
| wide_resnet50_2 | 384 | 224 | +0.010 | [-0.008, +0.033] | +0.049 | [-0.147, +0.171] | no |
| wide_resnet50_2 | 384 | 320 | +0.015 | [+0.002, +0.033] | -0.146 | [-0.293, +0.000] | AUROC |
| wide_resnet50_2 | 384 | 384 | +0.004 | [-0.009, +0.019] | +0.000 | [-0.098, +0.073] | no |
| wide_resnet50_2 | 512 | 224 | +0.008 | [-0.012, +0.030] | +0.073 | [-0.171, +0.195] | no |
| wide_resnet50_2 | 512 | 320 | +0.010 | [-0.002, +0.025] | -0.146 | [-0.268, +0.024] | no |
| wide_resnet50_2 | 512 | 384 | +0.005 | [-0.006, +0.020] | -0.024 | [-0.098, +0.073] | no |

## Input size chosen without the evaluation parts

In every split, the input size with the highest AUROC on the calibration half is used. All
other figures come from the other half (means of 200 splits).

The two columns on the right compare the false-reject rate with
256 pixels per part on the same good parts. This
comparison was added after the first results were seen; it is not part of the rule in D-036.
Its interval covers the choice of the 41 good parts only, not that of the defective parts,
which set the threshold.

| backbone | pixels per part | input size, times chosen | image AUROC | recall | false-reject rate (middle 80%) | change | 95% interval |
|---|---|---|---|---|---|---|---|
| resnet18 | 256 | 224: 2, 320: 124, 384: 74 | 0.966 | 0.982 | 0.493 (0.286 to 0.810) |  |  |
| resnet18 | 384 | 320: 46, 384: 154 | 0.970 | 0.983 | 0.309 (0.143 to 0.476) | -0.183 | [-0.272, -0.095] |
| resnet18 | 512 | 320: 176, 384: 24 | 0.970 | 0.987 | 0.348 (0.143 to 0.571) | -0.144 | [-0.239, -0.064] |
| wide_resnet50_2 | 256 | 224: 3, 320: 9, 384: 188 | 0.970 | 0.981 | 0.428 (0.143 to 0.671) |  |  |
| wide_resnet50_2 | 384 | 224: 4, 320: 91, 384: 105 | 0.971 | 0.977 | 0.295 (0.095 to 0.524) | -0.136 | [-0.205, -0.065] |
| wide_resnet50_2 | 512 | 224: 3, 320: 28, 384: 169 | 0.974 | 0.980 | 0.187 (0.095 to 0.286) | -0.243 | [-0.346, -0.146] |

## Live run with the best camera

120 parts at 60 parts per minute with the simulated PLC.
Camera 2560 x 1440 at 30 frames per second,
resnet18 at 320 pixels. The simulator renders its frames on the same CPU.

- UNINSPECTED: 0. Rejected without a result:
  0. Dropped frames: 0.
- NFR-03, every part gets a result: met.
- Design target NFR-02, trigger to acknowledged result p95 at most 150 ms:
  met (59.2 ms).
- Design target NFR-10, frame loop p95 at most 20 ms:
  met (4.2 ms).

| step (ms) | p50 | p95 | p99 |
|---|---|---|---|
| detect (per frame) | 3.370 | 3.637 | 6.053 |
| frame loop (per frame) | 3.494 | 4.191 | 6.170 |
| extract | 10.143 | 11.259 | 12.027 |
| score | 20.911 | 22.802 | 24.048 |
| trigger to decision | 40.733 | 45.238 | 45.916 |
| trigger to PLC acknowledgement | 52.061 | 59.227 | 60.243 |
