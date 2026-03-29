"""
Local PC Training Script - Garbage Classification
==================================================
Designed to mirror Edge Impulse Transfer Learning (Image) defaults
for a fair performance comparison.

Edge Impulse constraints matched:
  - Architecture : MobileNetV2 (ImageNet pretrained)
  - Input size   : 96x96 RGB
  - Learning rate: 0.0005 (Adam)
  - Epochs       : 30
  - Dropout      : 0.1
  - Dataset split: 80% train / 20% test (then 20% of train → validation)
  - Augmentation : horizontal flip + mild brightness/zoom (same options
                   available in Edge Impulse's augmentation toggle)

Dataset (Kaggle):
  https://www.kaggle.com/datasets/namanjain001/garbage-classification-dataset
  Expected folder layout after download:
    dataset/
      cardboard/  glass/  metal/  paper/  plastic/  trash/  ...
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# ─────────────────────────────────────────────────────────────
# CONFIGURATION  (mirrors Edge Impulse Transfer Learning defaults)
# ─────────────────────────────────────────────────────────────
CFG = {
    # --- Image (must match Edge Impulse project settings) ---
    "IMG_SIZE"        : 96,     # px  → same as Edge Impulse MobileNetV2 96x96
    "IMG_CHANNELS"    : 3,      # RGB

    # --- Hyperparameters (Edge Impulse default values) ---
    "EPOCHS"          : 30,     # "training cycles" in Edge Impulse UI
    "BATCH_SIZE"      : 32,
    "LEARNING_RATE"   : 0.0005, # Edge Impulse default
    "DROPOUT_RATE"    : 0.1,    # Edge Impulse default

    # --- Fine-tuning (Edge Impulse unfreezes the top portion of MobileNetV2) ---
    "FINE_TUNE"             : True,
    "FINE_TUNE_AT_LAYER"    : 100,   # unfreeze layers from this index onward
    "FINE_TUNE_EPOCHS"      : 10,    # additional epochs with a reduced LR
    "FINE_TUNE_LR"          : 0.00005,

    # --- Dataset split (Edge Impulse default: 80/20 train-test) ---
    "TEST_SPLIT"       : 0.2,   # held-out test set
    "VALID_SPLIT"      : 0.2,   # fraction of train set used for validation

    # --- Augmentation (matches Edge Impulse's augmentation options) ---
    "AUGMENT"          : True,
    "AUG_FLIP_H"       : True,
    "AUG_BRIGHTNESS"   : 0.2,
    "AUG_ZOOM"         : 0.1,
    "AUG_ROTATION"     : 10,    # degrees

    # --- Paths ---
    "DATASET_PATH"     : "./dataset",
    "OUTPUT_DIR"       : "./output",
    "MODEL_PATH"       : "./output/model_local.h5",
    "TFLITE_PATH"      : "./output/model_local.tflite",  # for edge comparison
    "HEADER_PATH"      : "./output/model_local.h",       # C header for MCU deployment
}

INPUT_SHAPE = (CFG["IMG_SIZE"], CFG["IMG_SIZE"], CFG["IMG_CHANNELS"])


# ─────────────────────────────────────────────────────────────
# 1. REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ─────────────────────────────────────────────────────────────
# 2. DATA LOADERS
# ─────────────────────────────────────────────────────────────
def build_generators(dataset_path: str, cfg: dict):
    """
    Returns (train_gen, val_gen, test_gen, class_names).

    Preprocessing: rescale to [0, 1]  ← same as Edge Impulse normalization.
    Augmentation : only applied to the train set, matching the options
                   available in Edge Impulse's augmentation panel.
    """
    img_size   = cfg["IMG_SIZE"]
    batch_size = cfg["BATCH_SIZE"]
    valid_split = cfg["VALID_SPLIT"]

    # --- Normalization (Edge Impulse normalizes pixel values to 0–1) ---
    rescale = 1.0 / 255.0

    if cfg["AUGMENT"]:
        train_datagen = ImageDataGenerator(
            rescale            = rescale,
            validation_split   = valid_split,
            horizontal_flip    = cfg["AUG_FLIP_H"],
            brightness_range   = [1 - cfg["AUG_BRIGHTNESS"],
                                  1 + cfg["AUG_BRIGHTNESS"]],
            zoom_range         = cfg["AUG_ZOOM"],
            rotation_range     = cfg["AUG_ROTATION"],
            fill_mode          = "nearest",
        )
    else:
        train_datagen = ImageDataGenerator(
            rescale          = rescale,
            validation_split = valid_split,
        )

    test_datagen = ImageDataGenerator(rescale=rescale)

    # ── Split dataset folder into train+val vs test ──────────────────────────
    # Edge Impulse lets you upload a pre-split dataset.  Here we simulate the
    # same 80/20 overall split by using a manual file split.
    train_val_path, test_path = split_dataset_on_disk(
        dataset_path,
        test_split  = cfg["TEST_SPLIT"],
        seed        = SEED,
    )

    train_gen = train_datagen.flow_from_directory(
        train_val_path,
        target_size  = (img_size, img_size),
        batch_size   = batch_size,
        class_mode   = "categorical",
        subset       = "training",
        shuffle      = True,
        seed         = SEED,
    )

    val_gen = train_datagen.flow_from_directory(
        train_val_path,
        target_size  = (img_size, img_size),
        batch_size   = batch_size,
        class_mode   = "categorical",
        subset       = "validation",
        shuffle      = False,
        seed         = SEED,
    )

    test_gen = test_datagen.flow_from_directory(
        test_path,
        target_size  = (img_size, img_size),
        batch_size   = batch_size,
        class_mode   = "categorical",
        shuffle      = False,
    )

    class_names = list(train_gen.class_indices.keys())
    print(f"\nClasses ({len(class_names)}): {class_names}")
    print(f"Train samples : {train_gen.samples}")
    print(f"Val   samples : {val_gen.samples}")
    print(f"Test  samples : {test_gen.samples}\n")

    return train_gen, val_gen, test_gen, class_names


def split_dataset_on_disk(src: str, test_split: float, seed: int):
    """
    Creates symlink-free copies (or folders with symlinks) separating
    train_val and test images. Uses a reproducible random split per class.

    Returns paths to (train_val_dir, test_dir).
    """
    import shutil, random

    random.seed(seed)
    base      = os.path.dirname(src)
    tv_dir    = os.path.join(base, "_split", "train_val")
    test_dir  = os.path.join(base, "_split", "test")

    if os.path.exists(tv_dir) and os.path.exists(test_dir):
        print("Dataset split already exists, reusing it.")
        return tv_dir, test_dir

    print("Creating train/test split …")
    classes = [
        d for d in os.listdir(src)
        if os.path.isdir(os.path.join(src, d))
    ]

    for cls in classes:
        cls_src = os.path.join(src, cls)
        images  = [
            f for f in os.listdir(cls_src)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        ]
        random.shuffle(images)

        n_test = max(1, int(len(images) * test_split))
        test_imgs  = images[:n_test]
        train_imgs = images[n_test:]

        for subset_dir, subset_imgs in [(tv_dir, train_imgs), (test_dir, test_imgs)]:
            dest = os.path.join(subset_dir, cls)
            os.makedirs(dest, exist_ok=True)
            for img in subset_imgs:
                shutil.copy2(os.path.join(cls_src, img), os.path.join(dest, img))

    return tv_dir, test_dir


# ─────────────────────────────────────────────────────────────
# 3. MODEL  (identical structure to what Edge Impulse generates)
# ─────────────────────────────────────────────────────────────
def build_model(num_classes: int, cfg: dict) -> Model:
    """
    MobileNetV2 + GlobalAveragePooling + Dropout + Dense (softmax).

    This is exactly the architecture Edge Impulse's Transfer Learning
    block produces for MobileNetV2 96x96.
    """
    base = MobileNetV2(
        input_shape = INPUT_SHAPE,
        alpha       = 0.35,         # width multiplier — Edge Impulse default for 96x96
                                    # (alpha=1.0 produces ~2.5MB, far too large for ESP32)
                                    # alpha=0.35 produces ~300KB, fits ESP32 flash
        include_top = False,
        weights     = "imagenet",   # same pretrained weights as Edge Impulse
    )
    base.trainable = False          # freeze backbone initially

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(cfg["DROPOUT_RATE"])(x)
    out = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=out)
    return model, base


def compile_model(model: Model, lr: float):
    model.compile(
        optimizer = Adam(learning_rate=lr),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"],
    )


# ─────────────────────────────────────────────────────────────
# 4. TRAINING
# ─────────────────────────────────────────────────────────────
def train(model, base_model, train_gen, val_gen, cfg: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    # ── Phase 1: train head only (frozen backbone) ───────────────────────────
    print("=" * 60)
    print("Phase 1 – Training classification head (backbone frozen)")
    print("=" * 60)

    compile_model(model, cfg["LEARNING_RATE"])

    callbacks_p1 = [
        ModelCheckpoint(
            cfg["MODEL_PATH"], monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
        CSVLogger(os.path.join(output_dir, "training_log_phase1.csv")),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5,
            min_lr=1e-6, verbose=1
        ),
    ]

    history1 = model.fit(
        train_gen,
        epochs          = cfg["EPOCHS"],
        validation_data = val_gen,
        callbacks       = callbacks_p1,
    )

    # ── Phase 2: fine-tune top layers of backbone ─────────────────────────────
    if cfg["FINE_TUNE"]:
        print("\n" + "=" * 60)
        print("Phase 2 – Fine-tuning (unfreezing top backbone layers)")
        print("=" * 60)

        # Load best weights from phase 1 before fine-tuning
        model.load_weights(cfg["MODEL_PATH"])

        base_model.trainable = True
        for layer in base_model.layers[: cfg["FINE_TUNE_AT_LAYER"]]:
            layer.trainable = False

        compile_model(model, cfg["FINE_TUNE_LR"])

        callbacks_p2 = [
            ModelCheckpoint(
                cfg["MODEL_PATH"], monitor="val_accuracy",
                save_best_only=True, verbose=1
            ),
            CSVLogger(os.path.join(output_dir, "training_log_phase2.csv")),
            EarlyStopping(
                monitor="val_loss", patience=7,
                restore_best_weights=True, verbose=1
            ),
        ]

        history2 = model.fit(
            train_gen,
            epochs          = cfg["FINE_TUNE_EPOCHS"],
            validation_data = val_gen,
            callbacks       = callbacks_p2,
        )
    else:
        history2 = None

    return history1, history2


# ─────────────────────────────────────────────────────────────
# 5. EVALUATION  (metrics that match Edge Impulse report output)
# ─────────────────────────────────────────────────────────────
def evaluate(model, test_gen, class_names: list, output_dir: str):
    print("\n" + "=" * 60)
    print("Evaluation on held-out test set")
    print("=" * 60)

    # Load best weights
    model.load_weights(CFG["MODEL_PATH"])

    test_gen.reset()
    y_pred_prob = model.predict(test_gen, verbose=1)
    y_pred      = np.argmax(y_pred_prob, axis=1)
    y_true      = test_gen.classes

    # ── Overall accuracy ──────────────────────────────────────────────────────
    acc = np.mean(y_pred == y_true)
    print(f"\nTest Accuracy : {acc * 100:.2f} %")

    # ── Per-class report ──────────────────────────────────────────────────────
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )
    print("\nClassification Report:\n", report)

    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Test Accuracy: {acc * 100:.2f}%\n\n")
        f.write(report)
    print(f"Report saved → {report_path}")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    _plot_confusion_matrix(cm, class_names, output_dir)

    # ── Save metrics as JSON (easy to copy into comparison table) ────────────
    metrics = {
        "test_accuracy"     : round(float(acc), 4),
        "num_classes"       : len(class_names),
        "class_names"       : class_names,
        "test_samples"      : int(len(y_true)),
        "img_size"          : CFG["IMG_SIZE"],
        "epochs_phase1"     : CFG["EPOCHS"],
        "fine_tune_epochs"  : CFG["FINE_TUNE_EPOCHS"] if CFG["FINE_TUNE"] else 0,
        "learning_rate"     : CFG["LEARNING_RATE"],
        "architecture"      : "MobileNetV2",
        "pretrained"        : "ImageNet",
    }
    json_path = os.path.join(output_dir, "metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics JSON  → {json_path}")

    return metrics


def _plot_confusion_matrix(cm, class_names, output_dir):
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) - 1)))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix – Local PC Model")
    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Confusion matrix → {path}")


# ─────────────────────────────────────────────────────────────
# 6. TRAINING CURVES  (to include in comparison report)
# ─────────────────────────────────────────────────────────────
def plot_history(history1, history2, output_dir: str):
    acc   = history1.history["accuracy"]
    val_a = history1.history["val_accuracy"]
    loss  = history1.history["loss"]
    val_l = history1.history["val_loss"]

    if history2:
        acc   += history2.history["accuracy"]
        val_a += history2.history["val_accuracy"]
        loss  += history2.history["loss"]
        val_l += history2.history["val_loss"]

    epochs = range(1, len(acc) + 1)
    phase1_end = len(history1.history["accuracy"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(epochs, acc,   label="Train Accuracy")
    ax1.plot(epochs, val_a, label="Val Accuracy")
    if history2:
        ax1.axvline(x=phase1_end, color="gray", linestyle="--", label="Fine-tune start")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True)

    # Loss
    ax2.plot(epochs, loss,  label="Train Loss")
    ax2.plot(epochs, val_l, label="Val Loss")
    if history2:
        ax2.axvline(x=phase1_end, color="gray", linestyle="--", label="Fine-tune start")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)

    plt.suptitle("Training Curves – Local PC Model (MobileNetV2)")
    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Training curves → {path}")


# ─────────────────────────────────────────────────────────────
# 7. EXPORT TO TFLite + C Header  (same format Edge Impulse exports)
# ─────────────────────────────────────────────────────────────
def export_tflite(model, tflite_path: str, header_path: str, train_gen=None):
    """
    Converts the model to int8-quantized TFLite — the same format that
    Edge Impulse produces for deployment to microcontrollers/edge boards.

    Also writes a .h C header file so the model can be embedded directly
    into MCU firmware (Arduino, STM32, etc.), matching the guide's requirement.
    """
    
    # Create representative dataset for full integer quantization calibration
    def representative_dataset():
        """
        Generator that yields representative input samples for quantization.
        Uses actual training data to calibrate the quantization parameters.
        """
        if train_gen is None:
            print("Warning: No training data provided for quantization calibration")
            return
        
        # Take ~100 samples for calibration (or fewer if dataset is smaller)
        num_calibration_samples = min(100, train_gen.samples)
        samples_yielded = 0
        
        # Reset generator to start from beginning
        train_gen.reset()
        
        for batch_images, _ in train_gen:
            # Yield each image individually (the converter expects single samples)
            for img in batch_images:
                if samples_yielded >= num_calibration_samples:
                    return  # Stop once we have enough samples
                
                # Add batch dimension: (96, 96, 3) -> (1, 96, 96, 3)
                # Keep as float32 in range [0, 1] - converter handles conversion
                yield [np.expand_dims(img, axis=0).astype(np.float32)]
                samples_yielded += 1
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Provide representative dataset for calibration (required for full int8 quantization)
    if train_gen is not None:
        converter.representative_dataset = representative_dataset
        # Full integer quantization: weights + activations in int8
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        print("Using FULL INTEGER quantization (int8 weights + activations)...")
    else:
        # Dynamic range quantization: only weights in int8, activations stay float32
        print("Using DYNAMIC RANGE quantization (int8 weights, float32 activations)...")
    
    tflite_model = converter.convert()

    os.makedirs(os.path.dirname(tflite_path), exist_ok=True)
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    size_kb = os.path.getsize(tflite_path) / 1024
    print(f"TFLite model  → {tflite_path}  ({size_kb:.1f} KB)")

    # ── Convert to C header (12 bytes per line, same as TFL_For_MCU.py) ──────
    hex_lines = [
        ", ".join([f"0x{byte:02x}" for byte in tflite_model[i:i + 12]])
        for i in range(0, len(tflite_model), 12)
    ]
    hex_array = ",\n  ".join(hex_lines)

    with open(header_path, "w") as f:
        f.write("const unsigned char model[] = {\n  ")
        f.write(hex_array + "\n")
        f.write("};\n\n")
        f.write(f"const unsigned int model_len = {len(tflite_model)};\n")

    print(f"C header      → {header_path}")
    return size_kb


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    print("TensorFlow version:", tf.__version__)
    print("GPU available:", tf.config.list_physical_devices("GPU"))
    print("\nConfiguration:")
    for k, v in CFG.items():
        print(f"  {k:25s}: {v}")
    print()

    # 1. Data
    train_gen, val_gen, test_gen, class_names = build_generators(
        CFG["DATASET_PATH"], CFG
    )
    num_classes = len(class_names)

    # 2. Model
    model, base_model = build_model(num_classes, CFG)
    model.summary()
    print(f"\nTotal params     : {model.count_params():,}")
    print(f"Trainable params : {sum(np.prod(v.shape) for v in model.trainable_weights):,}")

    # 3. Train
    history1, history2 = train(
        model, base_model, train_gen, val_gen, CFG, CFG["OUTPUT_DIR"]
    )

    # 4. Plot training curves
    plot_history(history1, history2, CFG["OUTPUT_DIR"])

    # 5. Evaluate (metrics comparable to Edge Impulse's "Model testing" tab)
    metrics = evaluate(model, test_gen, class_names, CFG["OUTPUT_DIR"])

    # 6. Export TFLite + C header (same format as Edge Impulse deployment output)
    size_kb = export_tflite(model, CFG["TFLITE_PATH"], CFG["HEADER_PATH"], train_gen)
    metrics["tflite_size_kb"] = round(size_kb, 1)

    # Update metrics JSON with model size
    with open(os.path.join(CFG["OUTPUT_DIR"], "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 60)
    print("DONE — summary for comparison table")
    print("=" * 60)
    print(f"  Test accuracy : {metrics['test_accuracy'] * 100:.2f} %")
    print(f"  TFLite size   : {size_kb:.1f} KB")
    print(f"  Classes       : {num_classes}")
    print(f"  Output folder : {CFG['OUTPUT_DIR']}/")


if __name__ == "__main__":
    main()
