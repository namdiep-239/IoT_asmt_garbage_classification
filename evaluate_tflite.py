"""
Evaluate the TFLite model on the test set.
Produces metrics directly comparable to Edge Impulse's "Model testing" tab.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

# ── Config (must match training settings) ────────────────────
TFLITE_PATH = "./output/model_local.tflite"
TEST_DIR    = "./_split/test"          # created by train_local.py
OUTPUT_DIR  = "./output"
IMG_SIZE    = 96
# ─────────────────────────────────────────────────────────────


def load_test_images(test_dir, img_size):
    class_names = sorted(os.listdir(test_dir))
    images, labels = [], []

    for label_idx, cls in enumerate(class_names):
        cls_dir = os.path.join(test_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in os.listdir(cls_dir):
            fpath = os.path.join(cls_dir, fname)
            try:
                img = Image.open(fpath).convert("RGB").resize((img_size, img_size))
                img = np.array(img, dtype=np.float32) / 255.0   # same normalisation as training
                images.append(img)
                labels.append(label_idx)
            except Exception:
                pass

    print(f"Loaded {len(images)} test images — classes: {class_names}")
    return np.array(images), np.array(labels), class_names


def run_tflite_inference(tflite_path, images):
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_dtype  = input_details[0]["dtype"]
    output_dtype = output_details[0]["dtype"]

    # Detect full int8 quantization (set by teammate's change)
    is_int8_input  = input_dtype == np.int8
    is_int8_output = output_dtype == np.int8

    if is_int8_input:
        in_scale, in_zero = input_details[0]["quantization"]   # (scale, zero_point)
        print(f"  Input  : int8  (scale={in_scale:.6f}, zero_point={in_zero})")
    else:
        print(f"  Input  : float32")

    if is_int8_output:
        out_scale, out_zero = output_details[0]["quantization"]
        print(f"  Output : int8  (scale={out_scale:.6f}, zero_point={out_zero})")
    else:
        print(f"  Output : float32")

    preds = []
    for img in images:
        if is_int8_input:
            # Convert float32 [0, 1] → int8 using stored quantization params
            img_q = np.round(img / in_scale + in_zero).clip(-128, 127).astype(np.int8)
            interpreter.set_tensor(input_details[0]["index"], img_q[np.newaxis])
        else:
            interpreter.set_tensor(input_details[0]["index"], img[np.newaxis])

        interpreter.invoke()
        out = interpreter.get_tensor(output_details[0]["index"])[0]

        if is_int8_output:
            # Convert int8 output → float32 probabilities
            out = (out.astype(np.float32) - out_zero) * out_scale

        preds.append(out)

    return np.array(preds)


def main():
    # 1. Load test images
    images, y_true, class_names = load_test_images(TEST_DIR, IMG_SIZE)

    # 2. Run TFLite inference
    print(f"Running inference with {TFLITE_PATH} ...")
    y_pred_prob = run_tflite_inference(TFLITE_PATH, images)
    y_pred      = np.argmax(y_pred_prob, axis=1)

    # 3. Metrics
    acc = np.mean(y_pred == y_true)
    print(f"\nTFLite Test Accuracy: {acc * 100:.2f}%")

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\nClassification Report (TFLite):\n", report)

    # 4. Save report
    report_path = os.path.join(OUTPUT_DIR, "classification_report_tflite.txt")
    with open(report_path, "w") as f:
        f.write(f"TFLite Test Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report)
    print(f"Report saved → {report_path}")

    # 5. Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) - 1)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix – TFLite Model")
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix_tflite.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Confusion matrix → {cm_path}")

    # 6. Save metrics JSON
    tflite_size_kb = os.path.getsize(TFLITE_PATH) / 1024
    metrics = {
        "model"         : "TFLite (quantized)",
        "test_accuracy" : round(float(acc), 4),
        "num_classes"   : len(class_names),
        "class_names"   : class_names,
        "test_samples"  : len(y_true),
        "tflite_size_kb": round(tflite_size_kb, 1),
    }
    json_path = os.path.join(OUTPUT_DIR, "metrics_tflite.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics JSON  → {json_path}")

    print("\n" + "=" * 50)
    print(f"  TFLite Accuracy : {acc * 100:.2f}%")
    print(f"  Model size      : {tflite_size_kb:.1f} KB")
    print("=" * 50)


if __name__ == "__main__":
    main()
