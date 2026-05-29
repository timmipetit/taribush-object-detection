"""Train a Teachable-Machine-compatible classifier from captured samples.

Reads images from <input>/<label>/*.jpg, fine-tunes a small dense head on top
of a frozen MobileNetV2 feature extractor, and writes <output>/model.tflite
plus <output>/labels.txt in Teachable Machine format ("0 label0\\n1 label1\\n").

Preprocessing mirrors detect_objects.py exactly:
  RGB -> center-crop to square -> resize 224x224 -> (x / 127.5) - 1.0
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE = 224


def setup_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)


def load_image(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    size = min(w, h)
    left = (w - size) // 2
    top = (h - size) // 2
    img = img.crop((left, top, left + size, top + size)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return (arr / 127.5) - 1.0


def discover_dataset(input_dir: Path) -> tuple[list[str], list[Path], list[int]]:
    labels = sorted(d.name for d in input_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    if len(labels) < 2:
        raise SystemExit(f"Need at least 2 label directories under {input_dir}, found {labels}")
    paths: list[Path] = []
    ys: list[int] = []
    for idx, label in enumerate(labels):
        images = sorted((input_dir / label).glob("*.jpg"))
        if not images:
            raise SystemExit(f"No .jpg files in {input_dir / label}")
        for p in images:
            paths.append(p)
            ys.append(idx)
        logging.info("  %s: %d samples (class %d)", label, len(images), idx)
    return labels, paths, ys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/training"))
    parser.add_argument("--output", type=Path, default=Path("data/usb"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--log", type=Path, default=Path("data/training.log"))
    args = parser.parse_args()

    setup_logging(args.log)
    logging.info("Starting training")
    logging.info("Input:  %s", args.input.resolve())
    logging.info("Output: %s", args.output.resolve())

    # Import TF lazily so --help works even without it installed.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf
    except ImportError as e:
        logging.error("TensorFlow is required for training. Install with: pip install '.[train]'")
        logging.error("Import error: %s", e)
        return 2

    logging.info("TensorFlow %s", tf.__version__)

    labels, paths, ys = discover_dataset(args.input)
    n_classes = len(labels)
    logging.info("Found %d classes, %d total samples", n_classes, len(paths))

    logging.info("Loading and preprocessing images...")
    X = np.stack([load_image(p) for p in paths], axis=0)
    y = np.asarray(ys, dtype=np.int32)
    logging.info("Image tensor shape: %s", X.shape)

    logging.info("Loading MobileNetV2 (ImageNet weights, frozen)...")
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    backbone.trainable = False

    # Pre-compute features once: massive speedup vs. running the backbone every epoch.
    logging.info("Extracting features (one-time pass through MobileNetV2)...")
    features = backbone.predict(X, batch_size=args.batch_size, verbose=0)
    logging.info("Feature tensor shape: %s", features.shape)

    head = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(features.shape[1],)),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    head.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    logging.info("Training head for %d epochs (batch=%d)...", args.epochs, args.batch_size)

    class LogCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            logging.info(
                "  epoch %d/%d - loss=%.4f acc=%.4f",
                epoch + 1, args.epochs, logs.get("loss", 0.0), logs.get("accuracy", 0.0),
            )

    head.fit(
        features, y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        verbose=0,
        callbacks=[LogCallback()],
    )

    # Combine backbone + head into a single model so the .tflite takes raw images.
    logging.info("Building combined backbone+head model for export...")
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    full = tf.keras.Model(inputs=inputs, outputs=head(backbone(inputs, training=False)))

    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "model.tflite"
    labels_path = args.output / "labels.txt"

    logging.info("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(full)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    model_path.write_bytes(tflite_bytes)
    logging.info("Wrote %s (%d bytes)", model_path, len(tflite_bytes))

    with labels_path.open("w") as f:
        for i, name in enumerate(labels):
            f.write(f"{i} {name}\n")
    logging.info("Wrote %s", labels_path)

    logging.info("Training complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
