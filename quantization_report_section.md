# Model Quantization for Edge Deployment

## Overview

After training the MobileNetV2 model on the full-precision (float32) pipeline, the model is converted to a quantized TFLite format suitable for deployment on microcontrollers and edge devices. This step is critical for IoT applications because raw Keras `.h5` models are far too large and computationally expensive to run on resource-constrained hardware such as the ESP32.

---

## Why Quantization?

Trained neural networks store weights and activations as 32-bit floating-point (float32) values. While this gives high numerical precision during training, it is impractical on microcontrollers for two reasons:

1. **Memory**: Most MCUs have only a few hundred kilobytes of flash and RAM. A float32 model cannot fit.
2. **Compute**: MCUs typically lack a floating-point unit (FPU) or hardware SIMD, so float32 inference is extremely slow.

**Post-Training Quantization (PTQ)** reduces the numerical precision of both weights and activations — typically to 8-bit integers (int8) — after the model has already been trained. This results in:
- Smaller model file size (roughly 4× over float32 weights alone)
- Faster inference on integer-capable hardware
- Lower power consumption

TensorFlow Lite provides built-in PTQ support via `TFLiteConverter`, and it produces the same `.tflite` binary format that Edge Impulse exports for MCU deployment.

---

## Quantization Method: Full Integer Quantization (int8)

Two common PTQ strategies exist in TFLite:

| Strategy | Weights | Activations | Input/Output | Notes |
|---|---|---|---|---|
| Dynamic range | int8 | float32 (at runtime) | float32 | Simple; no calibration data needed |
| **Full integer (int8)** | **int8** | **int8** | **int8** | **Requires calibration; best for MCU** |

This project uses **Full Integer Quantization**, which converts weights *and* activations (including the model's input/output tensors) to int8. This is the most MCU-friendly format because:
- No floating-point math is required anywhere in the inference path.
- The quantized model can be embedded directly as a C byte array (`.h` header file) and executed on bare-metal firmware (Arduino, ESP-IDF, etc.).

The converter configuration in `train_local.py` (`export_tflite` function, lines 489–503) is:

```python
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset   # calibration
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.int8
converter.inference_output_type = tf.int8
tflite_model = converter.convert()
```

- `tf.lite.Optimize.DEFAULT` enables weight quantization.
- `TFLITE_BUILTINS_INT8` restricts all ops to integer-only kernels.
- Setting `inference_input_type` and `inference_output_type` to `tf.int8` ensures the model's I/O is also integer, eliminating any float32 cast at the boundary.

---

## Representative Dataset Calibration

Full integer quantization must determine the dynamic range of every activation tensor in the network — i.e., the minimum and maximum values that each layer's output can take — in order to compute the correct int8 scale and zero-point parameters. This is done through **calibration** using a **representative dataset**.

The `representative_dataset()` generator (lines 462–487 of `train_local.py`) feeds approximately 100 real training images, one at a time, through the converter:

```python
def representative_dataset():
    num_calibration_samples = min(100, train_gen.samples)
    train_gen.reset()
    for batch_images, _ in train_gen:
        for img in batch_images:
            if samples_yielded >= num_calibration_samples:
                return
            yield [np.expand_dims(img, axis=0).astype(np.float32)]
            samples_yielded += 1
```

Each sample is a single float32 image in the `[0, 1]` range — the same normalisation used during training. The converter observes the activation distributions across all 100 samples and derives per-tensor quantization parameters (scale `s` and zero-point `z`) such that:

```
x_int8 = round(x_float32 / s) + z
```

Using actual training data (rather than random noise) is important: it ensures the calibration range covers the true distribution that the model will encounter at inference time.

---

## Inference with the Quantized Model

During inference, the raw image pixels must be re-quantized from float32 to int8 before being fed into the model. The `evaluate_tflite.py` script handles this automatically by reading the stored quantization parameters from the model's input tensor metadata (lines 59–76):

```python
in_scale, in_zero = input_details[0]["quantization"]
img_q = np.round(img / in_scale + in_zero).clip(-128, 127).astype(np.int8)
interpreter.set_tensor(input_details[0]["index"], img_q[np.newaxis])
```

Similarly, the int8 output logits are dequantized back to float32 probabilities before `argmax` is applied:

```python
out_scale, out_zero = output_details[0]["quantization"]
out_float = (out_int8.astype(np.float32) - out_zero) * out_scale
```

---

## Export as C Header for MCU Firmware

Once the `.tflite` binary is produced, `export_header.py` (and also `export_tflite` inside `train_local.py`) serialises the entire model as a C `unsigned char` array:

```c
const unsigned char model[] = {
  0x1c, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4c, 0x33, ...
};
const unsigned int model_len = 634675;
```

This `.h` file can be `#include`-d directly into MCU firmware (Arduino sketch, ESP-IDF component, etc.) and passed to `tflite::MicroInterpreter`. No filesystem or SD card is required — the model lives entirely in the MCU's flash memory.

---

## Results

### Model Size

| Format | Size | Notes |
|---|---|---|
| Keras `.h5` (float32) | 4.8 MB | Training artefact; not deployable on MCU |
| TFLite int8 (quantized) | **619.8 KB** | ~7.9× reduction; fits in ESP32 flash |

The 7.9× size reduction comes from two effects: (1) weights compressed from float32 (4 bytes) to int8 (1 byte), and (2) TFLite's flat-buffer serialisation format, which is more compact than HDF5.

### Accuracy

| Model | Test Accuracy | Notes |
|---|---|---|
| Float32 Keras (baseline) | **89.40%** | Evaluated with Keras `model.predict()` |
| TFLite int8 (quantized) | **79.00%** | Evaluated with `tf.lite.Interpreter` |
| **Accuracy drop** | **−10.40 pp** | Due to quantisation error |

#### Per-class breakdown

| Class | Float32 F1 | TFLite int8 F1 | Δ F1 |
|---|---|---|---|
| battery | 0.8989 | 0.8347 | −0.064 |
| biological | 0.9231 | 0.8842 | −0.039 |
| cardboard | 0.8802 | 0.7511 | −0.129 |
| metal | 0.8659 | 0.7775 | −0.088 |
| paper | 0.9056 | 0.7028 | −0.203 |

**cardboard** and **paper** suffer the largest accuracy drops after quantisation. These two classes share visual features (flat, light-coloured surfaces with printed patterns), making them harder to discriminate once the fine-grained activation values are rounded to 8-bit integers.

### Discussion of the Accuracy Gap

The 10.4 percentage-point drop is larger than typically expected for full int8 PTQ (~1–3 pp on standard benchmarks). Several factors contribute:

1. **Compact backbone (alpha = 0.35)**: The MobileNetV2 width multiplier is set to 0.35 to fit the ESP32, meaning the network already has very few filters per layer. With fewer parameters, each individual weight carries more information, so rounding errors have a proportionally larger effect on accuracy.

2. **Small calibration set (100 images)**: Only 100 samples were used for calibration. A larger calibration set (e.g., 500–1000 images, covering all classes evenly) would produce more accurate activation range estimates and reduce quantisation error.

3. **Heterogeneous class distributions**: If the 100 calibration images are not drawn uniformly from all 5 classes, some classes' activation ranges may be poorly estimated, leading to clipping artefacts.

**Potential improvements**:
- Increase the number of calibration samples (e.g., 500) and ensure class balance.
- Try **Quantisation-Aware Training (QAT)**, which simulates int8 rounding during training so the model learns to compensate. QAT typically closes the accuracy gap to < 1 pp.
- Experiment with dynamic-range quantisation (int8 weights, float32 activations) as a trade-off: slightly larger model but usually higher accuracy.

---

## Summary

| Step | Tool / Method | Output |
|---|---|---|
| Post-training quantisation | `TFLiteConverter` with full int8 | `model_local.tflite` (620 KB) |
| Calibration | 100 representative training images | Per-tensor scale & zero-point |
| C header export | `export_header.py` | `model_local.h` (embeddable in firmware) |
| Quantised evaluation | `evaluate_tflite.py` + `tf.lite.Interpreter` | 79.00% accuracy, confusion matrix |

The quantised model is small enough to fit in the ESP32's 4 MB flash alongside the firmware, and requires no floating-point operations, making real-time on-device garbage classification feasible.
