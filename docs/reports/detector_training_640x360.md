# Training of the carrier detector, input 640 x 360

> Generated file, do not edit. Data source: **synthetic**.
> Command: `lineguard detector-train --out artifacts/detector_640x360 --scenes 1600 --epochs 8 --input 640x360 --seed 0` · seed 0
> Hardware: Apple M5, Darwin arm64
> Versions: python 3.12.13, numpy 2.5.5, opencv-python-headless 5.1.0.95, scipy 1.18.1, torch 2.16.0, timm 1.0.32, onnx 1.24.0, onnxruntime 1.32.0, scikit-learn 1.10.0, asyncua 3.0.1

CenterNet-style network on a ResNet-18 backbone with ImageNet weights, input
640 x 360, output stride 4. Trained on 1600
simulated scenes with random belt, lane, lighting, blur, noise and foreign objects;
200 scenes with other belts and parts for validation.
Device: mps, 8 epochs. The weights of epoch 8
(validation loss 0.356) were exported.

Runs on the same device reproduce the data exactly; the weights can differ slightly,
because GPU kernels are not bit-exact.

The ONNX graph was compared with PyTorch on 20 scenes: the heatmaps
differ by at most 1.5e-06 (limit 1e-03).

| epoch | training loss | validation loss |
|---|---|---|
| 1 | 8.124 | 2.541 |
| 2 | 1.253 | 0.970 |
| 3 | 1.001 | 0.928 |
| 4 | 0.971 | 0.567 |
| 5 | 0.699 | 0.745 |
| 6 | 0.620 | 0.681 |
| 7 | 0.452 | 0.376 |
| 8 | 0.400 | 0.356 |
