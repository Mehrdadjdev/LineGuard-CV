# Network input size: mvtec / metal_nut

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard input-size --data data/mvtec --category metal_nut --backbones resnet18 wide_resnet50_2 --sizes 224 320 384 --max-bank 20000 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

Every row is a complete bundle: memory bank from 80% of the good training parts
(10% coreset, at most 20000 entries), run with ONNX Runtime.
Recall and false-reject rate are measured at a threshold that is set for 99% recall
on one half of the test set and judged on the other half (11 good,
48 defective): mean of
200 random splits and, in brackets, the range of the middle 80% of them.

**Read with care.** The sizes are compared on the test set, so the best row is optimistic; the
section "Size chosen without the evaluation parts" removes this effect. With
this few good parts, one part changes the false-reject rate of a split by
0.091. A false-reject rate can only be compared between rows with
a similar recall; AUROC and FPR at 95% recall do not depend on a threshold.

## Crops from the simulated belt

The simulated camera shows a part with 256 x 256 pixels. A larger network input
enlarges this image: it adds no detail, but every patch covers a smaller area of the part.

| backbone | input | bank | image AUROC | 95% interval | FPR at 95% recall | recall (middle 80%) | false-reject rate (middle 80%) |
|---|---|---|---|---|---|---|---|
| resnet18 | 224 | 13798 | 0.997 | [0.989, 1.000] | 0.000 | 0.981 (0.958 to 1.000) | 0.169 (0.000 to 0.364) |
| resnet18 | 320 | 20000 | 0.993 | [0.978, 1.000] | 0.045 | 0.985 (0.979 to 1.000) | 0.254 (0.000 to 0.545) |
| resnet18 | 384 | 20000 | 0.999 | [0.993, 1.000] | 0.000 | 0.994 (1.000 to 1.000) | 0.045 (0.000 to 0.091) |
| wide_resnet50_2 | 224 | 13798 | 0.998 | [0.992, 1.000] | 0.000 | 0.987 (0.938 to 1.000) | 0.090 (0.000 to 0.182) |
| wide_resnet50_2 | 320 | 20000 | 0.997 | [0.990, 1.000] | 0.000 | 0.983 (0.958 to 1.000) | 0.144 (0.000 to 0.273) |
| wide_resnet50_2 | 384 | 20000 | 0.997 | [0.989, 1.000] | 0.000 | 0.986 (0.979 to 1.000) | 0.142 (0.000 to 0.273) |

## Original images of the dataset

What a camera with a higher resolution could give.

| backbone | input | bank | image AUROC | 95% interval | FPR at 95% recall | recall (middle 80%) | false-reject rate (middle 80%) |
|---|---|---|---|---|---|---|---|
| resnet18 | 224 | 13798 | 0.996 | [0.986, 1.000] | 0.000 | 0.984 (0.958 to 1.000) | 0.188 (0.000 to 0.364) |
| resnet18 | 320 | 20000 | 0.997 | [0.986, 1.000] | 0.045 | 0.993 (0.979 to 1.000) | 0.055 (0.000 to 0.091) |
| resnet18 | 384 | 20000 | 1.000 | [0.997, 1.000] | 0.000 | 0.989 (0.958 to 1.000) | 0.048 (0.000 to 0.091) |
| wide_resnet50_2 | 224 | 13798 | 1.000 | [0.997, 1.000] | 0.000 | 0.985 (0.958 to 1.000) | 0.069 (0.000 to 0.182) |
| wide_resnet50_2 | 320 | 20000 | 0.999 | [0.995, 1.000] | 0.000 | 0.987 (0.979 to 1.000) | 0.093 (0.000 to 0.182) |
| wide_resnet50_2 | 384 | 20000 | 1.000 | [0.997, 1.000] | 0.000 | 0.994 (0.979 to 1.000) | 0.044 (0.000 to 0.091) |

## Size chosen without the evaluation parts

In every split, the size with the highest AUROC on the calibration half is used, and recall,
false-reject rate and AUROC come from the other half (means of 200 splits). This is
the honest figure for the whole procedure, the choice of the size included.

| backbone | images | input size, times chosen | image AUROC | recall | false-reject rate (middle 80%) |
|---|---|---|---|---|---|
| resnet18 | belt | 224: 96, 320: 19, 384: 85 | 0.996 | 0.979 | 0.095 (0.000 to 0.273) |
| resnet18 | original | 224: 75, 320: 64, 384: 61 | 0.995 | 0.980 | 0.057 (0.000 to 0.182) |
| wide_resnet50_2 | belt | 224: 156, 320: 22, 384: 22 | 0.998 | 0.983 | 0.102 (0.000 to 0.182) |
| wide_resnet50_2 | original | 224: 168, 320: 24, 384: 8 | 0.999 | 0.982 | 0.069 (0.000 to 0.182) |

## Latency per part (ms)

Belt crops, 4 threads on a laptop CPU, 90 parts after
15 warm-up parts, in 3 rounds in which all rows take turns.

| backbone | input | extract p50 | score p50 | total p50 | total p95 |
|---|---|---|---|---|---|
| resnet18 | 224 | 6.121 | 9.024 | 15.150 | 16.614 |
| resnet18 | 320 | 12.993 | 27.432 | 40.621 | 45.873 |
| resnet18 | 384 | 18.044 | 36.757 | 54.530 | 59.239 |
| wide_resnet50_2 | 224 | 29.763 | 26.394 | 56.402 | 61.808 |
| wide_resnet50_2 | 320 | 56.670 | 89.246 | 146.474 | 156.521 |
| wide_resnet50_2 | 384 | 80.805 | 128.952 | 208.973 | 227.393 |
