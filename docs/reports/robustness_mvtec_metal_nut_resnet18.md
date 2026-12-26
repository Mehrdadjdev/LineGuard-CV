# Robustness to drift: mvtec / metal_nut, resnet18

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard build --data data/mvtec --category metal_nut --out artifacts/bundles/mvtec_r18 --backbone resnet18 --ratio 0.1 --precision fp32 --calibration recall_target --seed 0 && lineguard robustness --bundle artifacts/bundles/mvtec_r18 --data data/mvtec` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

Synthetic lighting gain and Gaussian blur are applied to belt crops; the bundle
(resnet18, threshold 1.901) stays as shipped. The
55 good and 48 defective parts were used neither for the
memory bank nor for the threshold.

A level is acceptable when recall falls by at most 2% and the false-reject
rate rises by at most 5% (absolute) against gain 1.0.

- Usable gain, among the tested levels: **0.6 to 1**.
- Usable blur, among the tested levels: **sigma 0 to 0.5 px**.

Brightness and sharpness ratios are what the health monitoring measures on the same crops,
relative to the undisturbed ones. They translate the usable levels into alarm limits.

## Scores by defect type, undisturbed

Score divided by the threshold; 1.0 and above is rejected.

| type | parts | rejected | lowest | median | highest |
|---|---|---|---|---|---|
| good | 55 | 7 | 0.844 | 0.937 | 1.125 |
| bent | 13 | 13 | 1.204 | 1.452 | 1.572 |
| color | 11 | 11 | 1.139 | 1.376 | 1.565 |
| flip | 12 | 12 | 1.443 | 1.493 | 1.648 |
| scratch | 12 | 12 | 1.115 | 1.256 | 1.549 |

## Brightness

| gain | image AUROC | recall | false-reject rate | brightness ratio | sharpness ratio | acceptable |
|---|---|---|---|---|---|---|
| 0.500 | 0.998 | 1.000 | 0.182 | 0.500 | 1.017 | no |
| 0.600 | 0.998 | 1.000 | 0.109 | 0.600 | 1.008 | yes |
| 0.700 | 0.999 | 1.000 | 0.109 | 0.700 | 1.004 | yes |
| 0.800 | 0.999 | 1.000 | 0.091 | 0.800 | 1.003 | yes |
| 0.900 | 1.000 | 1.000 | 0.127 | 0.901 | 0.999 | yes |
| 1.000 | 1.000 | 1.000 | 0.127 | 1.000 | 1.000 | yes |
| 1.100 | 1.000 | 1.000 | 0.182 | 1.099 | 1.002 | no |
| 1.200 | 1.000 | 1.000 | 0.236 | 1.200 | 0.999 | no |
| 1.300 | 1.000 | 1.000 | 0.273 | 1.299 | 0.997 | no |
| 1.500 | 0.999 | 1.000 | 0.527 | 1.497 | 0.991 | no |

## Focus

| blur sigma (px) | image AUROC | recall | false-reject rate | brightness ratio | sharpness ratio | acceptable |
|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.127 | 1.000 | 1.000 | yes |
| 0.500 | 1.000 | 1.000 | 0.127 | 0.998 | 0.476 | yes |
| 0.750 | 0.999 | 1.000 | 0.200 | 0.995 | 0.131 | no |
| 1.000 | 0.999 | 1.000 | 0.327 | 0.993 | 0.055 | no |
| 1.500 | 0.992 | 1.000 | 0.800 | 0.992 | 0.018 | no |
| 2.000 | 0.968 | 1.000 | 1.000 | 0.991 | 0.009 | no |
