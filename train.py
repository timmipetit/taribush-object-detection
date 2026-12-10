"""Train a Teachable-Machine-compatible classifier from captured samples.

Reads images from <input>/<label>/*.jpg, fine-tunes a small dropout+dense head
on top of a frozen MobileNetV2 feature extractor with per-epoch image
augmentation, and writes <output>/model.tflite plus <output>/labels.txt in
Teachable Machine format ("0 label0\\n1 label1\\n").

Preprocessing mirrors detect_objects.py exactly:
  RGB -> center-crop to square -> resize 224x224 -> (x / 127.5) - 1.0
Augmentation (training only): horizontal flip, ±18° rotation, ±10% zoom,
±15% brightness. The exported TFLite model has no augmentation layers.
"""

import argparse
import contextlib
import io
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE = 224


def setup_logging(log_path: Path | None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, mode="w"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)


class Status:
    """Plain-language progress for the web UI, written as a small JSON file.

    The technical details still go to the log; this is what a non-technical
    user sees: what is happening, how far along, and a readable result.
    """

    def __init__(self, path: Path | None):
        self.path = path
        self.data: dict = {"state": "running", "started": time.time()}

    def update(self, **kw) -> None:
        self.data.update(kw)
        self.data["updated"] = time.time()
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        os.replace(tmp, self.path)  # atomic: the web UI never reads half a file

    def fail(self, message: str) -> None:
        self.update(state="error", step="Training failed", message=message)


def fmt_duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return "< 1 min"
    return f"{minutes} min"


def load_image(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    size = min(w, h)
    left = (w - size) // 2
    top = (h - size) // 2
    img = img.crop((left, top, left + size, top + size)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return (arr / 127.5) - 1.0


class DatasetError(Exception):
    """A problem with the photos that the user can fix (message is user-facing)."""


def discover_dataset(input_dir: Path) -> tuple[list[str], list[Path], list[int]]:
    labels = sorted(d.name for d in input_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    if len(labels) < 2:
        raise DatasetError(
            f"You need at least 2 labels with photos to train (found {len(labels)}). "
            "Create another label and capture some photos for it.")
    paths: list[Path] = []
    ys: list[int] = []
    for idx, label in enumerate(labels):
        images = sorted(p for p in (input_dir / label).glob("*.jpg") if not p.name.startswith("."))
        if not images:
            raise DatasetError(
                f'Label "{label}" has no photos yet. Capture some photos for it, or delete the label.')
        for p in images:
            paths.append(p)
            ys.append(idx)
        logging.info("  %s: %d samples (class %d)", label, len(images), idx)
    return labels, paths, ys


def stratified_split(paths: list[Path], ys: list[int], n_classes: int,
                     val_frac: float, seed: int = 42):
    """Split per class so every class is represented in val (when it has ≥2 samples)."""
    rng = random.Random(seed)
    by_class: dict[int, list[Path]] = {i: [] for i in range(n_classes)}
    for p, y in zip(paths, ys):
        by_class[y].append(p)
    train_paths, train_ys, val_paths, val_ys = [], [], [], []
    for cls, items in by_class.items():
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_frac))) if len(items) >= 5 else 0
        val_paths.extend(items[:n_val])
        val_ys.extend([cls] * n_val)
        train_paths.extend(items[n_val:])
        train_ys.extend([cls] * (len(items) - n_val))
    return train_paths, train_ys, val_paths, val_ys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/training"))
    parser.add_argument("--output", type=Path, default=Path("data/usb"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=6,
                        help="EarlyStopping patience on val_loss")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable augmentation (faster, lower generalization)")
    parser.add_argument("--log", type=Path, default=None,
                        help="Also write the log to this file (stdout always gets it)")
    parser.add_argument("--status", type=Path, default=None,
                        help="Write plain-language progress as JSON here (for the web UI)")
    args = parser.parse_args()

    setup_logging(args.log)
    status = Status(args.status)
    status.update(step="Getting ready", message="Starting up…", progress=0.0)
    try:
        return train(args, status)
    except DatasetError as e:
        logging.error("%s", e)
        status.fail(str(e))
        return 1
    except Exception as e:  # noqa: BLE001 - anything else: show it, keep the traceback in the log
        logging.exception("Training failed")
        status.fail(f"Something went wrong: {e}. See the technical details below.")
        return 1


def train(args, status: Status) -> int:
    logging.info("Starting training")
    logging.info("Input:  %s", args.input.resolve())
    logging.info("Output: %s", args.output.resolve())

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
    except ImportError as e:
        logging.error("TensorFlow is required for training. Install with: uv sync --extra train")
        logging.error("Import error: %s", e)
        status.fail("The training software is not installed on this device.")
        return 2

    logging.info("TensorFlow %s", tf.__version__)

    labels, paths, ys = discover_dataset(args.input)
    n_classes = len(labels)
    logging.info("Found %d classes, %d total samples", n_classes, len(paths))

    train_paths, train_ys, val_paths, val_ys = stratified_split(
        paths, ys, n_classes, args.val_frac
    )
    logging.info("Train: %d samples — Val: %d samples", len(train_paths), len(val_paths))

    counts = {name: ys.count(i) for i, name in enumerate(labels)}
    status.update(labels=counts, photos=len(paths))

    logging.info("Loading and preprocessing images...")
    total = len(train_paths) + len(val_paths)
    loaded = 0

    def load_all(ps: list[Path]) -> np.ndarray:
        nonlocal loaded
        arrs = []
        for p in ps:
            arrs.append(load_image(p))
            loaded += 1
            if loaded % 25 == 0 or loaded == total:
                status.update(step="Loading photos", message=f"Loading photos ({loaded} of {total})…",
                              progress=0.05 * loaded / total)
        return np.stack(arrs, axis=0)

    X_train = load_all(train_paths)
    y_train = np.asarray(train_ys, dtype=np.int32)
    if val_paths:
        X_val = load_all(val_paths)
        y_val = np.asarray(val_ys, dtype=np.int32)
    else:
        X_val = y_val = None
    logging.info("Train tensor shape: %s", X_train.shape)

    logging.info("Building model (MobileNetV2 frozen + augmentation + dropout head)...")
    status.update(step="Getting ready", message="Preparing the model…", progress=0.06)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    backbone.trainable = False

    # Reusable head, so the trained weights are shared between the training
    # graph (with augmentation) and the inference graph (without).
    head = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(backbone.output_shape[-1],)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ], name="classifier_head")

    train_inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = train_inputs
    if not args.no_augment:
        x = tf.keras.layers.RandomFlip("horizontal")(x)
        x = tf.keras.layers.RandomRotation(0.05)(x)        # ±18°
        x = tf.keras.layers.RandomZoom(0.1)(x)
        x = tf.keras.layers.RandomBrightness(0.15, value_range=(-1.0, 1.0))(x)
    x = backbone(x, training=False)
    train_outputs = head(x)
    train_model = tf.keras.Model(train_inputs, train_outputs, name="train_model")

    train_model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class LogCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            done = epoch + 1
            status.update(
                step="Learning",
                message=f"Round {done} of {args.epochs}",
                progress=0.06 + 0.86 * done / args.epochs,
            )
            msg = (f"  epoch {epoch + 1}/{args.epochs}"
                   f" - loss={logs.get('loss', 0.0):.4f}"
                   f" acc={logs.get('accuracy', 0.0):.4f}")
            if "val_loss" in logs:
                msg += (f" - val_loss={logs['val_loss']:.4f}"
                        f" val_acc={logs.get('val_accuracy', 0.0):.4f}")
            logging.info(msg)

    callbacks = [LogCallback()]
    val_data = None
    if X_val is not None:
        val_data = (X_val, y_val)
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=0,
        ))

    logging.info("Training up to %d epochs (batch=%d, augment=%s, val_frac=%.2f)...",
                 args.epochs, args.batch_size, not args.no_augment, args.val_frac)
    train_model.fit(
        X_train, y_train,
        validation_data=val_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        verbose=0,
        callbacks=callbacks,
    )

    status.update(step="Checking", message="Checking how well it works…", progress=0.93)
    per_label: dict[str, dict] = {}
    overall = None
    if val_data is not None:
        loss, acc = train_model.evaluate(X_val, y_val, verbose=0)
        overall = float(acc)
        logging.info("Best val_loss=%.4f val_acc=%.4f", loss, acc)
        # Per-class accuracy on the val set — quick sanity check.
        preds = train_model.predict(X_val, batch_size=args.batch_size, verbose=0).argmax(axis=1)
        for cls_idx, name in enumerate(labels):
            mask = y_val == cls_idx
            if mask.any():
                cls_acc = (preds[mask] == cls_idx).mean()
                logging.info("  val acc[%s] = %.3f (n=%d)", name, cls_acc, int(mask.sum()))
                per_label[name] = {"correct": int((preds[mask] == cls_idx).sum()), "tested": int(mask.sum())}

    # Build the inference graph WITHOUT augmentation layers so the exported
    # .tflite is lean and predictable.
    logging.info("Building inference model for export...")
    inf_inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    inf_outputs = head(backbone(inf_inputs, training=False))
    inference_model = tf.keras.Model(inf_inputs, inf_outputs, name="inference_model")

    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "model.tflite"
    labels_path = args.output / "labels.txt"

    logging.info("Converting to TFLite...")
    status.update(step="Saving", message="Saving the new model…", progress=0.96)
    converter = tf.lite.TFLiteConverter.from_keras_model(inference_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # The converter prints every tensor signature to stdout; keep that out of the log.
    with contextlib.redirect_stdout(io.StringIO()):
        tflite_bytes = converter.convert()
    model_path.write_bytes(tflite_bytes)
    logging.info("Wrote %s (%d bytes)", model_path, len(tflite_bytes))

    with labels_path.open("w") as f:
        for i, name in enumerate(labels):
            f.write(f"{i} {name}\n")
    logging.info("Wrote %s", labels_path)

    logging.info("Training complete.")
    status.update(
        state="done",
        step="Done",
        message="The new model is ready. Start detection to use it.",
        progress=1.0,
        duration=fmt_duration(time.time() - status.data["started"]),
        accuracy=overall,
        per_label=per_label,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
