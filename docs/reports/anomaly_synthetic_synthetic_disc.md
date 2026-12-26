# Anomaly detection: synthetic / synthetic_disc

> Generated file, do not edit. Data source: **synthetic**.
> Command: `lineguard evaluate --data data/synthetic --category synthetic_disc --backbones resnet18 wide_resnet50_2 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

These results come from generated parts with high-contrast defects. They show that the system works end to end; they are not accuracy claims.

Images: 200 good for training, 40 good and 100 defective for testing. Coreset ratio 10%.

## Ranking quality (full test set)

| backbone | build | image AUROC | 95% interval | pixel AUROC |
|---|---|---|---|---|
| resnet18 | protocol (100% bank) | 1.000 | [1.000, 1.000] | 0.995 |
| resnet18 | deployment (80% bank) | 1.000 | [1.000, 1.000] | 0.995 |
| resnet18 | in-line crops | 1.000 | [1.000, 1.000] | 0.996 |
| wide_resnet50_2 | protocol (100% bank) | 1.000 | [1.000, 1.000] | 0.995 |
| wide_resnet50_2 | deployment (80% bank) | 1.000 | [1.000, 1.000] | 0.995 |
| wide_resnet50_2 | in-line crops | 1.000 | [1.000, 1.000] | 0.995 |

## At the deployed threshold

The threshold is set on one half of the test set for 99% recall and judged on the
other half (20 good, 51 defective).
Offline values are the mean of 200 random splits. The in-line track uses
the first split only, so compare it with the "first split" columns. The calibration half holds 49 defective parts, fewer than 100, so a 99% recall target means zero misses and one part fixes the threshold.

Recall target of 99% (QT-01) on unseen parts: resnet18: reached, 1.0000 on average, 1.000 to 1.000 in the middle 80% of the splits; wide_resnet50_2: reached, 1.0000 on average, 1.000 to 1.000 in the middle 80% of the splits. A lower threshold trades false rejects for recall, so
false-reject rates are only comparable between rows with a similar recall. The intervals are
exact (Clopper-Pearson) and do not include the uncertainty of the threshold itself.

| backbone | track | recall | first split, 95% interval | false-reject rate | first split, 95% interval | F1 |
|---|---|---|---|---|---|---|
| resnet18 | offline | 1.000 | 1.000 [0.930, 1.000] | 0.000 | 0.000 [0.000, 0.168] | 1.000 |
| resnet18 | in-line | 1.000 | 1.000 [0.930, 1.000] | 0.000 | 0.000 [0.000, 0.168] | 1.000 |
| wide_resnet50_2 | offline | 1.000 | 1.000 [0.930, 1.000] | 0.000 | 0.000 [0.000, 0.168] | 1.000 |
| wide_resnet50_2 | in-line | 1.000 | 1.000 [0.930, 1.000] | 0.000 | 0.000 [0.000, 0.168] | 1.000 |

## Threshold without defective parts

Before the first defect has been collected, the threshold can only come from good parts. Here it
is the lowest one that rejects at most the allowed share of 40 good training parts
that are not in the memory bank. No test part is involved, so the full test set judges it
(deployment build, original images). With 40 parts, an allowance of 1% means that none of them may be rejected: the threshold sits just above the highest good score and depends on that one part, so the measured false-reject rate can be far above the allowance.
The rule says nothing about recall.

| backbone | allowed false rejects | good parts used | recall | 95% interval | false-reject rate | 95% interval |
|---|---|---|---|---|---|---|
| resnet18 | 1% | 40 | 1.000 | [0.964, 1.000] | 0.125 | [0.042, 0.268] |
| resnet18 | 5% | 40 | 1.000 | [0.964, 1.000] | 0.225 | [0.108, 0.385] |
| wide_resnet50_2 | 1% | 40 | 1.000 | [0.964, 1.000] | 0.075 | [0.016, 0.204] |
| wide_resnet50_2 | 5% | 40 | 1.000 | [0.964, 1.000] | 0.100 | [0.028, 0.237] |

## ROC operating points

ROC operating point, not a deployed threshold: read from the curve of the full test set
(deployment build).

| backbone | FPR at 99% recall | FPR at 95% recall |
|---|---|---|
| resnet18 | 0.000 | 0.000 |
| wide_resnet50_2 | 0.000 | 0.000 |

## Ablation: backbone and coreset ratio (protocol build)

| backbone | selection | ratio | bank size | image AUROC | pixel AUROC |
|---|---|---|---|---|---|
| resnet18 | greedy | 1% | 1568 | 1.000 | 0.996 |
| resnet18 | greedy | 10% | 15680 | 1.000 | 0.995 |
| resnet18 | greedy | 25% | 39200 | 1.000 | 0.995 |
| resnet18 | random | 1% | 1568 | 0.996 | 0.995 |
| wide_resnet50_2 | greedy | 1% | 1568 | 1.000 | 0.995 |
| wide_resnet50_2 | greedy | 10% | 15680 | 1.000 | 0.995 |
| wide_resnet50_2 | greedy | 25% | 39200 | 1.000 | 0.995 |
| wide_resnet50_2 | random | 1% | 1568 | 1.000 | 0.995 |
