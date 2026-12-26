# Network input size: mvtec / screw

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard input-size --data data/mvtec --category screw --backbones resnet18 wide_resnet50_2 --sizes 224 320 384 --max-bank 20000 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

Every row is a complete bundle: memory bank from 80% of the good training parts
(10% coreset, at most 20000 entries), run with ONNX Runtime.
Recall and false-reject rate are measured at a threshold that is set for 99% recall
on one half of the test set and judged on the other half (21 good,
59 defective): mean of
200 random splits and, in brackets, the range of the middle 80% of them.

**Read with care.** The sizes are compared on the test set, so the best row is optimistic; the
section "Size chosen without the evaluation parts" removes this effect. With
this few good parts, one part changes the false-reject rate of a split by
0.048. A false-reject rate can only be compared between rows with
a similar recall; AUROC and FPR at 95% recall do not depend on a threshold.

## Crops from the simulated belt

The simulated camera shows a part with 256 x 256 pixels. A larger network input
enlarges this image: it adds no detail, but every patch covers a smaller area of the part.

| backbone | input | bank | image AUROC | 95% interval | FPR at 95% recall | recall (middle 80%) | false-reject rate (middle 80%) |
|---|---|---|---|---|---|---|---|
| resnet18 | 224 | 20000 | 0.947 | [0.912, 0.977] | 0.341 | 0.982 (0.949 to 1.000) | 0.582 (0.429 to 0.714) |
| resnet18 | 320 | 20000 | 0.972 | [0.949, 0.991] | 0.195 | 0.983 (0.966 to 1.000) | 0.545 (0.238 to 0.857) |
| resnet18 | 384 | 20000 | 0.970 | [0.941, 0.992] | 0.195 | 0.982 (0.966 to 1.000) | 0.426 (0.238 to 0.619) |
| wide_resnet50_2 | 224 | 20000 | 0.934 | [0.889, 0.969] | 0.341 | 0.982 (0.949 to 1.000) | 0.595 (0.476 to 0.714) |
| wide_resnet50_2 | 320 | 20000 | 0.961 | [0.932, 0.987] | 0.244 | 0.983 (0.966 to 1.000) | 0.538 (0.286 to 0.762) |
| wide_resnet50_2 | 384 | 20000 | 0.974 | [0.949, 0.994] | 0.098 | 0.982 (0.949 to 1.000) | 0.420 (0.095 to 0.667) |

## Original images of the dataset

What a camera with a higher resolution could give.

| backbone | input | bank | image AUROC | 95% interval | FPR at 95% recall | recall (middle 80%) | false-reject rate (middle 80%) |
|---|---|---|---|---|---|---|---|
| resnet18 | 224 | 20000 | 0.929 | [0.885, 0.967] | 0.341 | 0.985 (0.949 to 1.000) | 0.604 (0.429 to 0.714) |
| resnet18 | 320 | 20000 | 0.977 | [0.955, 0.994] | 0.146 | 0.985 (0.966 to 1.000) | 0.349 (0.095 to 0.619) |
| resnet18 | 384 | 20000 | 0.972 | [0.944, 0.995] | 0.073 | 0.984 (0.949 to 1.000) | 0.459 (0.143 to 0.857) |
| wide_resnet50_2 | 224 | 20000 | 0.947 | [0.906, 0.976] | 0.317 | 0.985 (0.949 to 1.000) | 0.471 (0.333 to 0.571) |
| wide_resnet50_2 | 320 | 20000 | 0.977 | [0.948, 0.997] | 0.073 | 0.983 (0.949 to 1.000) | 0.283 (0.143 to 0.429) |
| wide_resnet50_2 | 384 | 20000 | 0.982 | [0.958, 0.998] | 0.049 | 0.988 (0.966 to 1.000) | 0.234 (0.095 to 0.333) |

## Size chosen without the evaluation parts

In every split, the size with the highest AUROC on the calibration half is used, and recall,
false-reject rate and AUROC come from the other half (means of 200 splits). This is
the honest figure for the whole procedure, the choice of the size included.

| backbone | images | input size, times chosen | image AUROC | recall | false-reject rate (middle 80%) |
|---|---|---|---|---|---|
| resnet18 | belt | 224: 2, 320: 124, 384: 74 | 0.966 | 0.982 | 0.493 (0.286 to 0.810) |
| resnet18 | original | 320: 145, 384: 55 | 0.971 | 0.984 | 0.372 (0.095 to 0.671) |
| wide_resnet50_2 | belt | 224: 3, 320: 9, 384: 188 | 0.970 | 0.981 | 0.428 (0.143 to 0.671) |
| wide_resnet50_2 | original | 224: 5, 320: 32, 384: 163 | 0.977 | 0.986 | 0.249 (0.095 to 0.381) |

## Latency per part (ms)

Belt crops, 4 threads on a laptop CPU, 90 parts after
15 warm-up parts, in 3 rounds in which all rows take turns.

| backbone | input | extract p50 | score p50 | total p50 | total p95 |
|---|---|---|---|---|---|
| resnet18 | 224 | 6.229 | 12.605 | 18.741 | 21.767 |
| resnet18 | 320 | 12.968 | 27.419 | 40.783 | 46.003 |
| resnet18 | 384 | 18.013 | 36.697 | 54.803 | 59.254 |
| wide_resnet50_2 | 224 | 29.534 | 45.462 | 74.792 | 78.754 |
| wide_resnet50_2 | 320 | 55.754 | 90.662 | 146.491 | 157.044 |
| wide_resnet50_2 | 384 | 77.740 | 124.519 | 202.130 | 221.535 |
