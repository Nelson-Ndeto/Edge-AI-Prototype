# Edge AI Prototype Report

## Objective
Train a lightweight image classifier, convert to TensorFlow Lite, and explain Edge benefits.

## Results (example)
- Dataset: synthetic dummy dataset (2 classes: plastic, paper)
- Model: MobileNetV2-based small classifier (trained from scratch)
- Example metrics (will vary by run):
  - Validation accuracy: ~0.80 (example; run to get real numbers)
  - Loss: depends on run

## Deployment steps
1. Train locally or in Colab.
2. Convert to TFLite with optimizations (`convert_tflite.py`).
3. Deploy `model.tflite` to Raspberry Pi / Edge device.
   - Use TensorFlow Lite runtime or `tflite-runtime` package for smaller footprint.
   - For Raspberry Pi: install `libatlas` and `tflite-runtime` wheel matching your Python version.
4. Use camera input and preprocess frames to 160x160, normalize to [0,1], then feed to interpreter.

## Edge AI benefits (short)
- Low latency: inference on-device avoids network round trips.
- Privacy: data stays on device.
- Offline functionality and lower bandwidth costs.
- Energy efficiency when using optimized models.

## Ethics, Limitations & Next steps
- Bias: ensure training set represents real-world distribution of recyclable items.
- Explainability: prefer simpler models or add explainability tools (Grad-CAM).
- Next: quantization-aware training, pruning, and on-device benchmarking.

