# Classical against trained carrier detector

> Generated file, do not edit. Data source: **synthetic**.
> Command: `lineguard detector-compare --model artifacts/detector artifacts/detector_640x360 --scenes 300 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

300 simulated scenes per scenario, none of them used for training. All detectors see
the same images. The trained ones learned from the same simulator, so these numbers
say nothing about a real camera.

Drift means lighting gain 0.8 with blur up to sigma 1.5 (half) and gain 0.6 with blur up
to sigma 3 (full). Foreign objects are up to four sheets, discs or tools per image. They lie
under the carriers and may touch them.

| scenario | detector | carriers | recall | precision | AP at IoU 0.5 | centre error (px, median) | with corners |
|---|---|---|---|---|---|---|---|
| nominal | classical | 582 | 1.000 | 1.000 | 1.000 | 0.009 | 1.000 |
| nominal | trained 320x180 | 582 | 1.000 | 1.000 | 1.000 | 2.678 | 1.000 |
| nominal | trained 640x360 | 582 | 1.000 | 0.975 | 1.000 | 2.755 | 1.000 |
| half drift | classical | 582 | 1.000 | 1.000 | 1.000 | 0.010 | 1.000 |
| half drift | trained 320x180 | 582 | 1.000 | 1.000 | 1.000 | 2.636 | 1.000 |
| half drift | trained 640x360 | 582 | 1.000 | 0.972 | 1.000 | 2.714 | 1.000 |
| full drift | classical | 582 | 1.000 | 1.000 | 1.000 | 0.012 | 1.000 |
| full drift | trained 320x180 | 582 | 1.000 | 1.000 | 1.000 | 2.615 | 1.000 |
| full drift | trained 640x360 | 582 | 1.000 | 0.970 | 1.000 | 2.743 | 1.000 |
| foreign objects | classical | 582 | 0.651 | 0.995 | 0.651 | 0.009 | 1.000 |
| foreign objects | trained 320x180 | 582 | 1.000 | 1.000 | 1.000 | 2.689 | 0.912 |
| foreign objects | trained 640x360 | 582 | 1.000 | 0.975 | 1.000 | 2.764 | 0.881 |

"With corners" is the share of found carriers whose corner quad could be fitted. A part
without corners is not cropped, gets no result, and the PLC rejects it.

## Latency of the detection step (ms per frame, CPU)

| detector | p50 | p95 | p99 |
|---|---|---|---|
| classical | 0.763 | 0.844 | 0.887 |
| trained 320x180 | 8.640 | 9.134 | 9.315 |
| trained 640x360 | 27.554 | 31.351 | 32.243 |
