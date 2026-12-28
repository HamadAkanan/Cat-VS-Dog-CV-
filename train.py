"""
Cat vs. Dog Training & Hyperparameter Tuning Pipeline.

Follows DL_Project_Guide.docx:
  - Downloads dataset from Kaggle (kagglehub) or Hugging Face (datasets), or reads local path.
  - Cleans corrupted files and reports class balance.
  - Performs stratified 70% Train / 15% Val / 15% Test split.
  - Applies data augmentation (flips, rotations, zoom, brightness/contrast).
  - Runs 3 hyperparameter experiments (Run A, Run B, Run C) matching draft slides.
  - Uses EarlyStopping + ReduceLROnPlateau.
  - Evaluates winner on held-out test set (Accuracy, Precision, Recall, F1, Confusion Matrix).
  - Saves plots & metrics JSON to outputs/ and best model to models/cat_dog_cnn.keras.

Usage examples:
  python train.py --source kaggle --epochs 25
  python train.py --source huggingface --epochs 25
  python train.py --source local --data-dir /kaggle/input/dog-and-cat-classification-dataset/PetImages
  python train.py --source kaggle --arch mobilenetv2 --epochs 15 --single-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.dataset_utils import (
    discover_image_paths,
    download_kaggle_dataset,
    export_huggingface_dataset,
    filter_corrupt_images,
    split_dataset,
)
from src.model import DEFAULT_IMG_SIZE, build_custom_cnn, build_mobilenetv2


EXPERIMENTS = [
    {"name": "Run A", "lr": 0.1, "batch_size": 64, "dropout": 0.4},
    {"name": "Run B", "lr": 0.01, "batch_size": 16, "dropout": 0.4},
    {"name": "Run C", "lr": 0.001, "batch_size": 32, "dropout": 0.4},
]


def _make_augmentation():
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomContrast(0.15),
        ],
        name="data_augmentation",
    )


def _decode_resize(path: tf.Tensor, label: tf.Tensor, img_size=DEFAULT_IMG_SIZE):
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, img_size)
    img = tf.cast(img, tf.float32) / 255.0
    return img, tf.cast(label, tf.float32)


def make_tf_dataset(
    paths: List[str],
    labels: List[int],
    batch_size: int,
    shuffle: bool = False,
    augment: bool = False,
):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 4096), seed=42)
    ds = ds.map(_decode_resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    if augment:
        aug = _make_augmentation()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def plot_training_curves(history: Dict[str, List[float]], out_path: Path, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    epochs = range(1, len(history["loss"]) + 1)

    axes[0].plot(epochs, history["loss"], label="Train Loss", color="#0a84ff", lw=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="#ff453a", lw=2)
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, history["accuracy"], label="Train Acc", color="#0a84ff", lw=2)
    axes[1].plot(epochs, history["val_accuracy"], label="Val Acc", color="#30d158", lw=2)
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, out_path: Path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Cat (0)", "Dog (1)"])
    ax.set_yticklabels(["Cat (0)", "Dog (1)"])
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("Confusion Matrix (Held-Out Test Set)")

    for i in range(2):
        for j in range(2):
            pct = cm_norm[i, j] * 100
            color = "white" if cm_norm[i, j] > 0.5 else "#1c1c1e"
            ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train Cat vs. Dog Classifier")
    parser.add_argument("--source", choices=["kaggle", "huggingface", "local"], default="kaggle")
    parser.add_argument("--kaggle-slug", default="bhavikjikadara/dog-and-cat-classification-dataset")
    parser.add_argument("--hf-repo", default="microsoft/cats_vs_dogs")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--arch", choices=["custom_cnn", "mobilenetv2"], default="custom_cnn")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-per-class", type=int, default=0, help="0 = use all images")
    parser.add_argument("--single-run", action="store_true", help="Only run Run C (lr=0.001, batch=32)")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--model-out", default="models/cat_dog_cnn.keras")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)

    # 1. Acquire Dataset
    if args.source == "kaggle":
        print(f"[1/5] Downloading Kaggle dataset: {args.kaggle_slug}")
        data_root = download_kaggle_dataset(args.kaggle_slug)
    elif args.source == "huggingface":
        print(f"[1/5] Downloading Hugging Face dataset: {args.hf_repo}")
        cap = args.max_per_class or None
        data_root = export_huggingface_dataset(args.hf_repo, max_per_class=cap)
    else:
        if not args.data_dir:
            raise ValueError("--data-dir is required when --source local")
        data_root = Path(args.data_dir)
    print(f"      Dataset root: {data_root}")

    # 2. Discover & Clean
    print("[2/5] Scanning and verifying images...")
    raw_paths, raw_labels, raw_stats = discover_image_paths(data_root)
    print(f"      Found {raw_stats['total_raw']} images (Cat: {raw_stats['cat_raw']}, Dog: {raw_stats['dog_raw']})")
    if raw_stats["total_raw"] == 0:
        raise RuntimeError(f"No Cat/Dog images found under {data_root}")

    cap = args.max_per_class or None
    paths, labels, dropped = filter_corrupt_images(raw_paths, raw_labels, max_per_class=cap)
    n_cat = sum(1 for y in labels if y == 0)
    n_dog = sum(1 for y in labels if y == 1)
    print(f"      Clean images: {len(paths)} (Cat: {n_cat}, Dog: {n_dog}, Dropped corrupt: {dropped})")

    # 3. Split 70 / 15 / 15
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(paths, labels)
    print(f"[3/5] Split -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # 4. Run Hyperparameter Experiments
    runs = [EXPERIMENTS[2]] if args.single_run else EXPERIMENTS
    best_val_loss = float("inf")
    best_model = None
    best_history = None
    best_cfg = None
    experiment_results = []

    print(f"[4/5] Running {len(runs)} experiment(s) with architecture={args.arch}...")
    for cfg in runs:
        print(f"\n--- {cfg['name']}: lr={cfg['lr']}, batch_size={cfg['batch_size']}, dropout={cfg['dropout']} ---")
        train_ds = make_tf_dataset(X_train, y_train, cfg["batch_size"], shuffle=True, augment=True)
        val_ds = make_tf_dataset(X_val, y_val, cfg["batch_size"], shuffle=False, augment=False)

        if args.arch == "custom_cnn":
            model = build_custom_cnn(learning_rate=cfg["lr"], dropout_rate=cfg["dropout"])
        else:
            model = build_mobilenetv2(learning_rate=cfg["lr"], dropout_rate=cfg["dropout"])

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
            ),
        ]

        hist = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=callbacks,
            verbose=1,
        )

        min_val_loss = float(min(hist.history["val_loss"]))
        max_val_acc = float(max(hist.history["val_accuracy"]))
        experiment_results.append({
            **cfg,
            "best_val_loss": round(min_val_loss, 4),
            "best_val_acc": round(max_val_acc, 4),
            "epochs_ran": len(hist.history["loss"]),
        })

        if min_val_loss < best_val_loss:
            best_val_loss = min_val_loss
            best_model = model
            best_history = hist.history
            best_cfg = cfg

    # 5. Evaluate Winner on Held-Out Test Set
    print(f"\n[5/5] Evaluating winner ({best_cfg['name']}) on held-out test set...")
    test_ds = make_tf_dataset(X_test, y_test, best_cfg["batch_size"], shuffle=False, augment=False)
    probs = best_model.predict(test_ds, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    y_true = np.array(y_test)

    acc = float(accuracy_score(y_true, preds))
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    cm = confusion_matrix(y_true, preds)

    best_model.save(args.model_out)
    plot_training_curves(best_history, out_dir / "training_curves.png", f"{args.arch} ({best_cfg['name']})")
    plot_confusion_matrix(cm, out_dir / "confusion_matrix.png")

    metrics = {
        "architecture": args.arch,
        "dataset_source": args.source,
        "dataset_counts": {"train": len(X_train), "val": len(X_val), "test": len(X_test), "cat": n_cat, "dog": n_dog, "dropped": dropped},
        "winning_experiment": best_cfg,
        "experiments": experiment_results,
        "test_metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
        },
        "confusion_matrix": cm.tolist(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("\n=== Final Test Set Metrics ===")
    print(json.dumps(metrics["test_metrics"], indent=2))
    print(f"Saved model   -> {args.model_out}")
    print(f"Saved metrics -> {out_dir / 'metrics.json'}")
    print(f"Saved plots   -> {out_dir / 'training_curves.png'}, {out_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
