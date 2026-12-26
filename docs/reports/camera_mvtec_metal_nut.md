# Pixels per part: mvtec / metal_nut

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard camera-study --data data/mvtec --category metal_nut --backbones resnet18 wide_resnet50_2 --sizes 224 320 384 --scales 1 1.5 2 --max-bank 20000 --live-parts 120 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

The simulated camera gets more pixels for the same field of view, belt speed and part rate.
Everything else is the procedure of the input size study: complete bundles from belt crops
(10% coreset, at most 20000 entries), run with ONNX Runtime, threshold
set for 99% recall on one half of the test set and judged on the other half
(11 good, 48 defective): mean of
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
| resnet18 | 256 | 224 | 0.997 | [0.989, 1.000] | 0.000 | 0.981 (0.958 to 1.000) | 0.169 (0.000 to 0.364) |
| resnet18 | 256 | 320 | 0.993 | [0.978, 1.000] | 0.045 | 0.985 (0.979 to 1.000) | 0.254 (0.000 to 0.545) |
| resnet18 | 256 | 384 | 0.999 | [0.993, 1.000] | 0.000 | 0.994 (1.000 to 1.000) | 0.045 (0.000 to 0.091) |
| resnet18 | 384 | 224 | 0.997 | [0.988, 1.000] | 0.000 | 0.984 (0.958 to 1.000) | 0.154 (0.000 to 0.273) |
| resnet18 | 384 | 320 | 0.997 | [0.989, 1.000] | 0.000 | 0.986 (0.979 to 1.000) | 0.123 (0.000 to 0.273) |
| resnet18 | 384 | 384 | 0.999 | [0.996, 1.000] | 0.000 | 0.989 (0.958 to 1.000) | 0.047 (0.000 to 0.091) |
| resnet18 | 512 | 224 | 0.998 | [0.991, 1.000] | 0.000 | 0.983 (0.958 to 1.000) | 0.157 (0.000 to 0.364) |
| resnet18 | 512 | 320 | 0.999 | [0.993, 1.000] | 0.000 | 0.992 (0.979 to 1.000) | 0.045 (0.000 to 0.091) |
| resnet18 | 512 | 384 | 1.000 | [1.000, 1.000] | 0.000 | 0.994 (0.958 to 1.000) | 0.037 (0.000 to 0.091) |
| wide_resnet50_2 | 256 | 224 | 0.998 | [0.992, 1.000] | 0.000 | 0.987 (0.938 to 1.000) | 0.090 (0.000 to 0.182) |
| wide_resnet50_2 | 256 | 320 | 0.997 | [0.990, 1.000] | 0.000 | 0.983 (0.958 to 1.000) | 0.144 (0.000 to 0.273) |
| wide_resnet50_2 | 256 | 384 | 0.997 | [0.989, 1.000] | 0.000 | 0.986 (0.979 to 1.000) | 0.142 (0.000 to 0.273) |
| wide_resnet50_2 | 384 | 224 | 0.999 | [0.996, 1.000] | 0.000 | 0.984 (0.958 to 1.000) | 0.069 (0.000 to 0.182) |
| wide_resnet50_2 | 384 | 320 | 0.999 | [0.995, 1.000] | 0.000 | 0.985 (0.958 to 1.000) | 0.080 (0.000 to 0.182) |
| wide_resnet50_2 | 384 | 384 | 0.999 | [0.993, 1.000] | 0.000 | 0.985 (0.979 to 1.000) | 0.078 (0.000 to 0.182) |
| wide_resnet50_2 | 512 | 224 | 1.000 | [0.997, 1.000] | 0.000 | 0.989 (0.958 to 1.000) | 0.049 (0.000 to 0.091) |
| wide_resnet50_2 | 512 | 320 | 1.000 | [0.997, 1.000] | 0.000 | 0.987 (0.979 to 1.000) | 0.081 (0.000 to 0.182) |
| wide_resnet50_2 | 512 | 384 | 1.000 | [0.997, 1.000] | 0.000 | 0.989 (0.979 to 1.000) | 0.052 (0.000 to 0.091) |

## Change against 256 pixels per part

Same network input, same parts. The intervals come from resampling the 115
test parts (22 good) in pairs. "Clear" names the figures whose interval excludes zero:
0 of 12 rows have one. The intervals are not corrected for the number
of rows.

| backbone | pixels per part | input | AUROC change | 95% interval | FPR at 95% recall, change | 95% interval | clear |
|---|---|---|---|---|---|---|---|
| resnet18 | 384 | 224 | +0.000 | [-0.004, +0.004] | +0.000 | [-0.091, +0.091] | no |
| resnet18 | 384 | 320 | +0.004 | [+0.000, +0.014] | -0.045 | [-0.136, +0.000] | no |
| resnet18 | 384 | 384 | +0.000 | [-0.000, +0.003] | +0.000 | [-0.091, +0.000] | no |
| resnet18 | 512 | 224 | +0.001 | [-0.001, +0.005] | +0.000 | [-0.091, +0.000] | no |
| resnet18 | 512 | 320 | +0.006 | [+0.000, +0.018] | -0.045 | [-0.136, +0.000] | no |
| resnet18 | 512 | 384 | +0.001 | [+0.000, +0.007] | +0.000 | [-0.091, +0.000] | no |
| wide_resnet50_2 | 384 | 224 | +0.001 | [-0.000, +0.004] | +0.000 | [-0.091, +0.000] | no |
| wide_resnet50_2 | 384 | 320 | +0.002 | [+0.000, +0.007] | +0.000 | [-0.047, +0.000] | no |
| wide_resnet50_2 | 384 | 384 | +0.001 | [-0.001, +0.006] | +0.000 | [-0.045, +0.045] | no |
| wide_resnet50_2 | 512 | 224 | +0.001 | [+0.000, +0.006] | +0.000 | [-0.091, +0.000] | no |
| wide_resnet50_2 | 512 | 320 | +0.002 | [+0.000, +0.009] | +0.000 | [-0.047, +0.000] | no |
| wide_resnet50_2 | 512 | 384 | +0.002 | [+0.000, +0.008] | +0.000 | [-0.091, +0.000] | no |

## Input size chosen without the evaluation parts

In every split, the input size with the highest AUROC on the calibration half is used. All
other figures come from the other half (means of 200 splits).

The two columns on the right compare the false-reject rate with
256 pixels per part on the same good parts. This
comparison was added after the first results were seen; it is not part of the rule in D-036.
Its interval covers the choice of the 22 good parts only, not that of the defective parts,
which set the threshold.

| backbone | pixels per part | input size, times chosen | image AUROC | recall | false-reject rate (middle 80%) | change | 95% interval |
|---|---|---|---|---|---|---|---|
| resnet18 | 256 | 224: 96, 320: 19, 384: 85 | 0.996 | 0.979 | 0.095 (0.000 to 0.273) |  |  |
| resnet18 | 384 | 224: 86, 320: 35, 384: 79 | 0.997 | 0.980 | 0.087 (0.000 to 0.273) | -0.008 | [-0.047, +0.029] |
| resnet18 | 512 | 224: 85, 320: 54, 384: 61 | 0.997 | 0.983 | 0.057 (0.000 to 0.091) | -0.038 | [-0.086, -0.001] |
| wide_resnet50_2 | 256 | 224: 156, 320: 22, 384: 22 | 0.998 | 0.983 | 0.102 (0.000 to 0.182) |  |  |
| wide_resnet50_2 | 384 | 224: 151, 320: 29, 384: 20 | 0.999 | 0.983 | 0.075 (0.000 to 0.182) | -0.028 | [-0.062, -0.005] |
| wide_resnet50_2 | 512 | 224: 180, 320: 20 | 1.000 | 0.989 | 0.057 (0.000 to 0.091) | -0.046 | [-0.118, -0.005] |

## Live run with the best camera

120 parts at 60 parts per minute with the simulated PLC.
Camera 2560 x 1440 at 30 frames per second,
resnet18 at 384 pixels. The simulator renders its frames on the same CPU.

- UNINSPECTED: 0. Rejected without a result:
  0. Dropped frames: 0.
- NFR-03, every part gets a result: met.
- Design target NFR-02, trigger to acknowledged result p95 at most 150 ms:
  met (73.9 ms).
- Design target NFR-10, frame loop p95 at most 20 ms:
  met (4.4 ms).

| step (ms) | p50 | p95 | p99 |
|---|---|---|---|
| detect (per frame) | 3.527 | 3.882 | 6.278 |
| frame loop (per frame) | 3.652 | 4.401 | 6.496 |
| extract | 14.814 | 15.582 | 17.044 |
| score | 31.819 | 34.006 | 35.558 |
| trigger to decision | 56.445 | 60.249 | 62.294 |
| trigger to PLC acknowledgement | 65.956 | 73.945 | 78.665 |
