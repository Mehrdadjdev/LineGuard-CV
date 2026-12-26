# Robustness to drift: synthetic / synthetic_disc, resnet18

> Generated file, do not edit. Data source: **synthetic**.
> Command: `lineguard build --data data/synthetic --category synthetic_disc --out artifacts/bundles/synthetic --backbone resnet18 --ratio 0.1 --precision fp32 --calibration recall_target --seed 0 && lineguard robustness --bundle artifacts/bundles/synthetic --data data/synthetic` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

Synthetic lighting gain and Gaussian blur are applied to belt crops; the bundle
(resnet18, threshold 1.315) stays as shipped. The
60 good and 51 defective parts were used neither for the
memory bank nor for the threshold.

A level is acceptable when recall falls by at most 2% and the false-reject
rate rises by at most 5% (absolute) against gain 1.0.

- Usable gain, among the tested levels: **0.5 to 1.3**.
- Usable blur, among the tested levels: **sigma 0 to 1 px**.

Brightness and sharpness ratios are what the health monitoring measures on the same crops,
relative to the undisturbed ones. They translate the usable levels into alarm limits.

## Scores by defect type, undisturbed

Score divided by the threshold; 1.0 and above is rejected.

| type | parts | rejected | lowest | median | highest |
|---|---|---|---|---|---|
| good | 60 | 0 | 0.594 | 0.654 | 0.717 |
| dent | 13 | 13 | 1.651 | 1.981 | 2.236 |
| missing_hole | 13 | 13 | 1.252 | 1.310 | 1.431 |
| scratch | 12 | 12 | 1.535 | 1.678 | 1.901 |
| stain | 13 | 13 | 1.655 | 1.763 | 2.103 |

## Brightness

| gain | image AUROC | recall | false-reject rate | brightness ratio | sharpness ratio | acceptable |
|---|---|---|---|---|---|---|
| 0.500 | 1.000 | 1.000 | 0.000 | 0.500 | 1.040 | yes |
| 0.600 | 1.000 | 1.000 | 0.000 | 0.600 | 1.023 | yes |
| 0.700 | 1.000 | 1.000 | 0.000 | 0.700 | 1.013 | yes |
| 0.800 | 1.000 | 1.000 | 0.000 | 0.800 | 1.010 | yes |
| 0.900 | 1.000 | 1.000 | 0.000 | 0.900 | 1.005 | yes |
| 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | yes |
| 1.100 | 1.000 | 1.000 | 0.000 | 1.100 | 1.001 | yes |
| 1.200 | 1.000 | 1.000 | 0.000 | 1.200 | 1.000 | yes |
| 1.300 | 1.000 | 1.000 | 0.050 | 1.300 | 1.000 | yes |
| 1.500 | 0.977 | 1.000 | 1.000 | 1.468 | 1.041 | no |

## Focus

| blur sigma (px) | image AUROC | recall | false-reject rate | brightness ratio | sharpness ratio | acceptable |
|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | yes |
| 0.500 | 1.000 | 1.000 | 0.000 | 0.999 | 0.498 | yes |
| 0.750 | 1.000 | 1.000 | 0.000 | 0.999 | 0.167 | yes |
| 1.000 | 1.000 | 1.000 | 0.000 | 0.998 | 0.088 | yes |
| 1.500 | 1.000 | 1.000 | 1.000 | 0.998 | 0.038 | no |
| 2.000 | 0.940 | 1.000 | 1.000 | 0.998 | 0.020 | no |
