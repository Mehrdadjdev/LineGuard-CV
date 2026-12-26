# Robustness to drift: mvtec / metal_nut, wide_resnet50_2

> Generated file, do not edit. Data source: **mvtec**.
> Command: `lineguard build --data data/mvtec --category metal_nut --out artifacts/bundles/mvtec_wrn --backbone wide_resnet50_2 --ratio 0.1 --precision fp32 --calibration recall_target --seed 0 && lineguard robustness --bundle artifacts/bundles/mvtec_wrn --data data/mvtec` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

The simulated camera adds a constant lighting gain or Gaussian blur before its noise; the bundle
(wide_resnet50_2, threshold 2.103) stays as shipped. The
55 good and 48 defective parts were used neither for the
memory bank nor for the threshold.

A level is acceptable when recall falls by at most 2% and the false-reject
rate rises by at most 5% (absolute) against gain 1.0.

- Usable gain, among the tested levels: **0.6 to 1.2**.
- Usable blur, among the tested levels: **sigma 0 to 0.75 px**.

Brightness and sharpness ratios are what the health monitoring measures on the same crops,
relative to the undisturbed ones. They translate the usable levels into alarm limits.

## Scores by defect type, undisturbed

Score divided by the threshold; 1.0 and above is rejected.

| type | parts | rejected | lowest | median | highest |
|---|---|---|---|---|---|
| good | 55 | 5 | 0.823 | 0.913 | 1.068 |
| bent | 13 | 13 | 1.067 | 1.324 | 1.471 |
| color | 11 | 11 | 1.094 | 1.326 | 1.486 |
| flip | 12 | 12 | 1.387 | 1.473 | 1.592 |
| scratch | 12 | 12 | 1.050 | 1.270 | 1.455 |

## Brightness

| gain | image AUROC | recall | false-reject rate | brightness ratio | sharpness ratio | acceptable |
|---|---|---|---|---|---|---|
| 0.500 | 0.998 | 1.000 | 0.364 | 0.501 | 1.079 | no |
| 0.600 | 0.998 | 1.000 | 0.127 | 0.600 | 1.052 | yes |
| 0.700 | 0.999 | 1.000 | 0.073 | 0.700 | 1.025 | yes |
| 0.800 | 0.999 | 1.000 | 0.055 | 0.800 | 1.016 | yes |
| 0.900 | 0.999 | 1.000 | 0.036 | 0.901 | 0.998 | yes |
| 1.000 | 0.999 | 1.000 | 0.091 | 1.000 | 1.000 | yes |
| 1.100 | 0.999 | 1.000 | 0.091 | 1.099 | 1.004 | yes |
| 1.200 | 1.000 | 1.000 | 0.091 | 1.200 | 1.013 | yes |
| 1.300 | 0.998 | 1.000 | 0.182 | 1.306 | 1.215 | no |
| 1.500 | 0.995 | 1.000 | 0.491 | 1.515 | 1.353 | no |

## Focus

| blur sigma (px) | image AUROC | recall | false-reject rate | brightness ratio | sharpness ratio | acceptable |
|---|---|---|---|---|---|---|
| 0.000 | 0.999 | 1.000 | 0.091 | 1.000 | 1.000 | yes |
| 0.500 | 0.998 | 1.000 | 0.055 | 1.004 | 0.892 | yes |
| 0.750 | 0.998 | 1.000 | 0.073 | 1.011 | 0.683 | yes |
| 1.000 | 0.998 | 1.000 | 0.236 | 1.018 | 0.503 | no |
| 1.250 | 0.997 | 1.000 | 0.545 | 1.027 | 0.362 | no |
| 1.500 | 0.994 | 1.000 | 0.836 | 1.037 | 0.263 | no |
| 2.000 | 0.991 | 1.000 | 1.000 | 1.065 | 0.136 | no |
