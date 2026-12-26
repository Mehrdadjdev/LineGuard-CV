# Anomaly detection: mvtec / metal_nut

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard evaluate --data data/mvtec --category metal_nut --backbones resnet18 wide_resnet50_2 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

Images: 220 good for training, 22 good and 93 defective for testing. Coreset ratio 10%.

## Ranking quality (full test set)

| backbone | build | image AUROC | 95% interval | pixel AUROC |
|---|---|---|---|---|
| resnet18 | protocol (100% bank) | 0.999 | [0.994, 1.000] | 0.979 |
| resnet18 | deployment (80% bank) | 0.996 | [0.986, 1.000] | 0.980 |
| resnet18 | in-line crops | 0.996 | [0.987, 1.000] | 0.975 |
| wide_resnet50_2 | protocol (100% bank) | 0.999 | [0.994, 1.000] | 0.986 |
| wide_resnet50_2 | deployment (80% bank) | 1.000 | [0.997, 1.000] | 0.986 |
| wide_resnet50_2 | in-line crops | 0.997 | [0.989, 1.000] | 0.983 |

## Comparison with the published result

| metric | published | this implementation |
|---|---|---|
| image AUROC | 1.000 | 0.999 |
| pixel AUROC | 0.984 | 0.986 |

Published: Roth et al., CVPR 2022, tables S1 and S2, PatchCore-10%. Same backbone, coreset ratio and protocol. One difference:
the paper re-weights the image score with the neighbourhood of the nearest bank entry; here
the image score is the highest patch distance. Requirement QT-03 (image AUROC no more than
0.02 below the published value) is met.

## At the deployed threshold

The threshold is set on one half of the test set for 99% recall and judged on the
other half (11 good, 48 defective).
Offline values are the mean of 200 random splits. The in-line track uses
the first split only, so compare it with the "first split" columns. The calibration half holds 45 defective parts, fewer than 100, so a 99% recall target means zero misses and one part fixes the threshold.

Recall target of 99% (QT-01) on unseen parts: resnet18: NOT reached, 0.9836 on average, 0.958 to 1.000 in the middle 80% of the splits; wide_resnet50_2: NOT reached, 0.9854 on average, 0.958 to 1.000 in the middle 80% of the splits. A lower threshold trades false rejects for recall, so
false-reject rates are only comparable between rows with a similar recall. The intervals are
exact (Clopper-Pearson) and do not include the uncertainty of the threshold itself.

| backbone | track | recall | first split, 95% interval | false-reject rate | first split, 95% interval | F1 |
|---|---|---|---|---|---|---|
| resnet18 | offline | 0.984 | 1.000 [0.926, 1.000] | 0.188 | 0.182 [0.023, 0.518] | 0.971 |
| resnet18 | in-line | 1.000 | 1.000 [0.926, 1.000] | 0.182 | 0.182 [0.023, 0.518] | 0.980 |
| wide_resnet50_2 | offline | 0.985 | 0.979 [0.889, 0.999] | 0.069 | 0.091 [0.002, 0.413] | 0.985 |
| wide_resnet50_2 | in-line | 1.000 | 1.000 [0.926, 1.000] | 0.091 | 0.091 [0.002, 0.413] | 0.990 |

## Threshold without defective parts

Before the first defect has been collected, the threshold can only come from good parts. Here it
is the lowest one that rejects at most the allowed share of 44 good training parts
that are not in the memory bank. No test part is involved, so the full test set judges it
(deployment build, original images). With 44 parts, an allowance of 1% means that none of them may be rejected: the threshold sits just above the highest good score and depends on that one part, so the measured false-reject rate can be far above the allowance.
The rule says nothing about recall.

| backbone | allowed false rejects | good parts used | recall | 95% interval | false-reject rate | 95% interval |
|---|---|---|---|---|---|---|
| resnet18 | 1% | 44 | 0.989 | [0.942, 1.000] | 0.136 | [0.029, 0.349] |
| resnet18 | 5% | 44 | 0.989 | [0.942, 1.000] | 0.182 | [0.052, 0.403] |
| wide_resnet50_2 | 1% | 44 | 0.989 | [0.942, 1.000] | 0.045 | [0.001, 0.228] |
| wide_resnet50_2 | 5% | 44 | 0.989 | [0.942, 1.000] | 0.045 | [0.001, 0.228] |

## ROC operating points

ROC operating point, not a deployed threshold: read from the curve of the full test set
(deployment build).

| backbone | FPR at 99% recall | FPR at 95% recall |
|---|---|---|
| resnet18 | 0.273 | 0.000 |
| wide_resnet50_2 | 0.045 | 0.000 |

## Ablation: backbone and coreset ratio (protocol build)

| backbone | selection | ratio | bank size | image AUROC | pixel AUROC |
|---|---|---|---|---|---|
| resnet18 | greedy | 1% | 1724 | 0.997 | 0.977 |
| resnet18 | greedy | 10% | 17248 | 0.999 | 0.979 |
| resnet18 | greedy | 25% | 43120 | 0.998 | 0.979 |
| resnet18 | random | 1% | 1724 | 0.920 | 0.968 |
| wide_resnet50_2 | greedy | 1% | 1724 | 0.999 | 0.986 |
| wide_resnet50_2 | greedy | 10% | 17248 | 0.999 | 0.986 |
| wide_resnet50_2 | greedy | 25% | 43120 | 0.998 | 0.986 |
| wide_resnet50_2 | random | 1% | 1724 | 0.951 | 0.980 |
