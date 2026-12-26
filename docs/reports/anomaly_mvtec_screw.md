# Anomaly detection: mvtec / screw

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard evaluate --data data/mvtec --category screw --backbones resnet18 wide_resnet50_2 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

Images: 320 good for training, 41 good and 119 defective for testing. Coreset ratio 10%.

## Ranking quality (full test set)

| backbone | build | image AUROC | 95% interval | pixel AUROC |
|---|---|---|---|---|
| resnet18 | protocol (100% bank) | 0.964 | [0.936, 0.988] | 0.992 |
| resnet18 | deployment (80% bank) | 0.931 | [0.890, 0.969] | 0.990 |
| resnet18 | in-line crops | 0.926 | [0.880, 0.965] | 0.991 |
| wide_resnet50_2 | protocol (100% bank) | 0.975 | [0.951, 0.991] | 0.990 |
| wide_resnet50_2 | deployment (80% bank) | 0.947 | [0.906, 0.976] | 0.989 |
| wide_resnet50_2 | in-line crops | 0.941 | [0.899, 0.975] | 0.988 |

## Comparison with the published result

| metric | published | this implementation |
|---|---|---|
| image AUROC | 0.970 | 0.975 |
| pixel AUROC | 0.994 | 0.990 |

Published: Roth et al., CVPR 2022, tables S1 and S2, PatchCore-10%. Same backbone, coreset ratio and protocol. One difference:
the paper re-weights the image score with the neighbourhood of the nearest bank entry; here
the image score is the highest patch distance. Requirement QT-03 (image AUROC no more than
0.02 below the published value) is met.

## At the deployed threshold

The threshold is set on one half of the test set for 99% recall and judged on the
other half (21 good, 59 defective).
Offline values are the mean of 200 random splits. The in-line track uses
the first split only, so compare it with the "first split" columns. The calibration half holds 60 defective parts, fewer than 100, so a 99% recall target means zero misses and one part fixes the threshold.

Recall target of 99% (QT-01) on unseen parts: resnet18: NOT reached, 0.9852 on average, 0.949 to 1.000 in the middle 80% of the splits; wide_resnet50_2: NOT reached, 0.9850 on average, 0.949 to 1.000 in the middle 80% of the splits. A lower threshold trades false rejects for recall, so
false-reject rates are only comparable between rows with a similar recall. The intervals are
exact (Clopper-Pearson) and do not include the uncertainty of the threshold itself.

| backbone | track | recall | first split, 95% interval | false-reject rate | first split, 95% interval | F1 |
|---|---|---|---|---|---|---|
| resnet18 | offline | 0.985 | 1.000 [0.939, 1.000] | 0.604 | 0.619 [0.384, 0.819] | 0.896 |
| resnet18 | in-line | 0.983 | 0.983 [0.909, 1.000] | 0.524 | 0.524 [0.298, 0.743] | 0.906 |
| wide_resnet50_2 | offline | 0.985 | 0.983 [0.909, 1.000] | 0.471 | 0.333 [0.146, 0.570] | 0.915 |
| wide_resnet50_2 | in-line | 1.000 | 1.000 [0.939, 1.000] | 0.476 | 0.476 [0.257, 0.702] | 0.922 |

## Threshold without defective parts

Before the first defect has been collected, the threshold can only come from good parts. Here it
is the lowest one that rejects at most the allowed share of 64 good training parts
that are not in the memory bank. No test part is involved, so the full test set judges it
(deployment build, original images). With 64 parts, an allowance of 1% means that none of them may be rejected: the threshold sits just above the highest good score and depends on that one part, so the measured false-reject rate can be far above the allowance.
The rule says nothing about recall.

| backbone | allowed false rejects | good parts used | recall | 95% interval | false-reject rate | 95% interval |
|---|---|---|---|---|---|---|
| resnet18 | 1% | 64 | 0.571 | [0.477, 0.662] | 0.024 | [0.001, 0.129] |
| resnet18 | 5% | 64 | 0.857 | [0.781, 0.915] | 0.146 | [0.056, 0.292] |
| wide_resnet50_2 | 1% | 64 | 0.647 | [0.554, 0.732] | 0.000 | [0.000, 0.086] |
| wide_resnet50_2 | 5% | 64 | 0.857 | [0.781, 0.915] | 0.195 | [0.088, 0.349] |

## ROC operating points

ROC operating point, not a deployed threshold: read from the curve of the full test set
(deployment build).

| backbone | FPR at 99% recall | FPR at 95% recall |
|---|---|---|
| resnet18 | 0.561 | 0.341 |
| wide_resnet50_2 | 0.439 | 0.317 |

## Ablation: backbone and coreset ratio (protocol build)

| backbone | selection | ratio | bank size | image AUROC | pixel AUROC |
|---|---|---|---|---|---|
| resnet18 | greedy | 1% | 2508 | 0.949 | 0.984 |
| resnet18 | greedy | 10% | 25088 | 0.964 | 0.992 |
| resnet18 | greedy | 25% | 62720 | 0.963 | 0.991 |
| resnet18 | random | 1% | 2508 | 0.537 | 0.962 |
| wide_resnet50_2 | greedy | 1% | 2508 | 0.923 | 0.984 |
| wide_resnet50_2 | greedy | 10% | 25088 | 0.975 | 0.990 |
| wide_resnet50_2 | greedy | 25% | 62720 | 0.969 | 0.990 |
| wide_resnet50_2 | random | 1% | 2508 | 0.566 | 0.964 |
