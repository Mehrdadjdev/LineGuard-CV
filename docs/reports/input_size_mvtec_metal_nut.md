# Network input size: mvtec / metal_nut

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard input-size --data data/mvtec --category metal_nut --backbones resnet18 wide_resnet50_2 --sizes 224 320 384 --max-bank 20000 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

Every row is a complete bundle: memory bank from 80% of the good training parts
(10% coreset, at most 20000 entries), run with ONNX Runtime.
Recall and false-reject rate are measured at a threshold that is set for 99% recall
on one half of the test set and judged on the other half (11 good,
48 defective): mean and range of 5 random splits.

**Read with care.** The sizes are compared on the test set, so the best row is optimistic. With
this few good parts, one part changes the false-reject rate of a split by
0.091. A false-reject rate can only be compared between rows with
a similar recall; AUROC and FPR at 95% recall do not depend on a threshold.

## Crops from the simulated belt

The simulated camera shows a part with 256 x 256 pixels. A larger network input
enlarges this image: it adds no detail, but every patch covers a smaller area of the part.

| backbone | input | bank | image AUROC | 95% interval | FPR at 95% recall | recall (range) | false-reject rate (range) |
|---|---|---|---|---|---|---|---|
| resnet18 | 224 | 13798 | 0.997 | [0.989, 1.000] | 0.000 | 0.992 (0.958 to 1.000) | 0.164 (0.000 to 0.273) |
| resnet18 | 320 | 20000 | 0.993 | [0.978, 1.000] | 0.045 | 0.988 (0.979 to 1.000) | 0.255 (0.091 to 0.545) |
| resnet18 | 384 | 20000 | 0.999 | [0.993, 1.000] | 0.000 | 1.000 (1.000 to 1.000) | 0.055 (0.000 to 0.091) |
| wide_resnet50_2 | 224 | 13798 | 0.998 | [0.992, 1.000] | 0.000 | 1.000 (1.000 to 1.000) | 0.073 (0.000 to 0.091) |
| wide_resnet50_2 | 320 | 20000 | 0.997 | [0.990, 1.000] | 0.000 | 0.983 (0.958 to 1.000) | 0.127 (0.091 to 0.182) |
| wide_resnet50_2 | 384 | 20000 | 0.997 | [0.989, 1.000] | 0.000 | 0.988 (0.979 to 1.000) | 0.145 (0.091 to 0.273) |

## Original images of the dataset

What a camera with a higher resolution could give.

| backbone | input | bank | image AUROC | 95% interval | FPR at 95% recall | recall (range) | false-reject rate (range) |
|---|---|---|---|---|---|---|---|
| resnet18 | 224 | 13798 | 0.996 | [0.986, 1.000] | 0.000 | 0.992 (0.958 to 1.000) | 0.291 (0.000 to 0.455) |
| resnet18 | 320 | 20000 | 0.997 | [0.986, 1.000] | 0.045 | 0.996 (0.979 to 1.000) | 0.055 (0.000 to 0.091) |
| resnet18 | 384 | 20000 | 1.000 | [0.997, 1.000] | 0.000 | 0.983 (0.958 to 1.000) | 0.055 (0.000 to 0.091) |
| wide_resnet50_2 | 224 | 13798 | 1.000 | [0.997, 1.000] | 0.000 | 0.971 (0.958 to 0.979) | 0.018 (0.000 to 0.091) |
| wide_resnet50_2 | 320 | 20000 | 0.999 | [0.995, 1.000] | 0.000 | 0.988 (0.979 to 1.000) | 0.091 (0.091 to 0.091) |
| wide_resnet50_2 | 384 | 20000 | 1.000 | [0.997, 1.000] | 0.000 | 1.000 (1.000 to 1.000) | 0.055 (0.000 to 0.091) |

## Latency per part (ms)

Belt crops, 4 threads on a laptop CPU, 90 parts after
15 warm-up parts, in 3 rounds in which all rows take turns.

| backbone | input | extract p50 | score p50 | total p50 | total p95 |
|---|---|---|---|---|---|
| resnet18 | 224 | 6.532 | 9.213 | 15.672 | 18.046 |
| resnet18 | 320 | 12.900 | 26.548 | 39.412 | 44.933 |
| resnet18 | 384 | 18.082 | 36.636 | 54.446 | 59.269 |
| wide_resnet50_2 | 224 | 29.641 | 28.336 | 58.222 | 62.860 |
| wide_resnet50_2 | 320 | 56.381 | 90.478 | 147.556 | 159.716 |
| wide_resnet50_2 | 384 | 77.786 | 130.994 | 209.433 | 235.185 |
