"""Train the reproduced powertrain PENN model.

Example:
    python scripts/train_penn.py --epochs 1 --max-train-files 20 --max-val-files 5
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tqdm import tqdm


# Allow running this file directly from the scripts directory.
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from src.config import MAP_DIR, OUTPUT_DIR, TRAIN_DATA_DIR, VAL_DATA_DIR, default_vehicle_params
from src.data_io import collect_min_max, prepare_sequence, save_norm_params
from src.eta_map import load_default_maps
from src.penn_model import build_powertrain_parameter_nn_multihead, set_seed
from src.simulation import train_or_eval_sequence_tf


def parse_args():
    parser = argparse.ArgumentParser(description="Train reproduced powertrain PENN model")
    parser.add_argument("--epochs", type=int, default=10, help="number of epochs")
    parser.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate")
    parser.add_argument("--seed", type=int, default=40, help="random seed")
    parser.add_argument("--max-train-files", type=int, default=None, help="limit training files for smoke tests")
    parser.add_argument("--max-val-files", type=int, default=None, help="limit validation files for smoke tests")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="output directory")
    parser.add_argument("--save-prefix", type=str, default="reproduced_penn", help="model filename prefix")
    return parser.parse_args()


def mean_metric(metric_rows, key):
    values = [float(row[key]) for row in metric_rows if key in row]
    return float(np.mean(values)) if values else float("nan")


def main():
    args = parse_args()
    set_seed(args.seed)

    # The physics step uses tf.numpy_function to query efficiency maps.
    # Eager mode makes reproduction/debugging errors easier to read.
    tf.config.run_functions_eagerly(True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = args.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print("Loading motor-efficiency maps ...")
    maps = load_default_maps(MAP_DIR)
    vehicle_params = default_vehicle_params(*maps)

    train_files = sorted(TRAIN_DATA_DIR.glob("*.csv"))
    val_files = sorted(VAL_DATA_DIR.glob("*.csv"))
    if args.max_train_files is not None:
        train_files = train_files[: args.max_train_files]
    if args.max_val_files is not None:
        val_files = val_files[: args.max_val_files]

    print(f"Training sequences: {len(train_files)}")
    print(f"Validation sequences: {len(val_files)}")
    if not train_files:
        raise RuntimeError(f"No public training sequences were found in: {TRAIN_DATA_DIR}")

    print("Computing training-set min/max statistics ...")
    norm_params = collect_min_max(train_files)
    norm_path = model_dir / f"{args.save_prefix}_norm_params.npz"
    save_norm_params(norm_path, norm_params)
    print(f"Saved normalization parameters: {norm_path}")

    print("Building the multi-head PENN parameter network ...")
    model = build_powertrain_parameter_nn_multihead()
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)
    model.summary()

    history_path = log_dir / f"{args.save_prefix}_history.csv"
    fieldnames = [
        "epoch",
        "train_loss",
        "train_p_total",
        "train_p_f",
        "train_p_r",
        "train_tout_f",
        "train_tout_r",
        "val_loss",
        "val_p_total",
        "val_p_f",
        "val_p_r",
        "val_tout_f",
        "val_tout_r",
        "lr",
    ]

    best_val_loss = float("inf")
    best_path = model_dir / f"{args.save_prefix}_best.keras"
    final_path = model_dir / f"{args.save_prefix}_final.keras"

    with open(history_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            print(f"\n========== Epoch {epoch}/{args.epochs} ==========")
            random.shuffle(train_files)

            train_metrics = []
            for file_path in tqdm(train_files, desc="train"):
                try:
                    seq = prepare_sequence(file_path)
                    seq_tensor = tf.convert_to_tensor(seq, dtype=tf.float32)
                    metrics = train_or_eval_sequence_tf(model, seq_tensor, norm_params, vehicle_params, optimizer=optimizer)
                    train_metrics.append({k: float(v.numpy()) for k, v in metrics.items()})
                except Exception as exc:
                    print(f"[train skipped] {file_path.name}: {exc}")

            val_metrics = []
            for file_path in tqdm(val_files, desc="validate"):
                try:
                    seq = prepare_sequence(file_path)
                    seq_tensor = tf.convert_to_tensor(seq, dtype=tf.float32)
                    metrics = train_or_eval_sequence_tf(model, seq_tensor, norm_params, vehicle_params, optimizer=None)
                    val_metrics.append({k: float(v.numpy()) for k, v in metrics.items()})
                except Exception as exc:
                    print(f"[validation skipped] {file_path.name}: {exc}")

            row = {
                "epoch": epoch,
                "train_loss": mean_metric(train_metrics, "loss"),
                "train_p_total": mean_metric(train_metrics, "loss_p_total"),
                "train_p_f": mean_metric(train_metrics, "loss_p_f"),
                "train_p_r": mean_metric(train_metrics, "loss_p_r"),
                "train_tout_f": mean_metric(train_metrics, "loss_tout_f"),
                "train_tout_r": mean_metric(train_metrics, "loss_tout_r"),
                "val_loss": mean_metric(val_metrics, "loss"),
                "val_p_total": mean_metric(val_metrics, "loss_p_total"),
                "val_p_f": mean_metric(val_metrics, "loss_p_f"),
                "val_p_r": mean_metric(val_metrics, "loss_p_r"),
                "val_tout_f": mean_metric(val_metrics, "loss_tout_f"),
                "val_tout_r": mean_metric(val_metrics, "loss_tout_r"),
                "lr": float(tf.keras.backend.get_value(optimizer.learning_rate)),
            }
            writer.writerow(row)
            f.flush()

            print(
                "Epoch summary: "
                f"train_loss={row['train_loss']:.4f}, "
                f"val_loss={row['val_loss']:.4f}, "
                f"val_p_total={row['val_p_total']:.4f}"
            )

            # Save the best validation model. Without validation, save each epoch.
            if np.isfinite(row["val_loss"]) and row["val_loss"] < best_val_loss:
                best_val_loss = row["val_loss"]
                model.save(best_path)
                print(f"Saved current best model: {best_path}")

    model.save(final_path)
    if not best_path.exists():
        model.save(best_path)
        print(f"No validation best was recorded; copied the final model to: {best_path}")
    print(f"\nTraining complete. Final model: {final_path}")
    if best_path.exists():
        print(f"Best model: {best_path}")
    print(f"Training history: {history_path}")
    print(f"Normalization parameters: {norm_path}")


if __name__ == "__main__":
    main()
