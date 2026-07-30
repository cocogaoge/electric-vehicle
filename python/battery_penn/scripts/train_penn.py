from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import tensorflow as tf
from tqdm import tqdm

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from src.battery_constants import get_battery_constants
from src.config import (
    LOG_OUTPUT_DIR,
    MODEL_OUTPUT_DIR,
    REPOSITORY_ROOT,
    TRAIN_DATA_DIR,
    TRAIN_LONG_DIR,
    TRAIN_SHORT_DIR,
)
from src.data_io import list_csv_files, read_sequence_tensor, write_file_list
from src.penn_model import build_battery_penn_model
from src.simulation import train_on_sequence


def parse_args():
    parser = argparse.ArgumentParser(description="Train the battery PENN model")
    parser.add_argument("--epochs", type=int, default=50, help="number of epochs; the final run used 50")
    parser.add_argument(
        "--stage",
        choices=["final", "short", "long", "short_then_long"],
        default="final",
        help="training stage: final, short, long, or short_then_long",
    )
    parser.add_argument("--short-epochs", type=int, default=None, help="short-stage epochs; defaults to --epochs")
    parser.add_argument("--long-epochs", type=int, default=None, help="long-stage epochs; defaults to --epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--max-train-files", type=int, default=None, help="limit CSV files for smoke testing")
    parser.add_argument("--max-steps-per-file", type=int, default=None, help="limit recurrence steps for smoke testing")
    parser.add_argument("--save-prefix", type=str, default="reproduced_battery_penn", help="output model filename prefix")
    parser.add_argument("--seed", type=int, default=40, help="random seed")
    return parser.parse_args()


def _stage_plan(args):
    """Build the stage schedule from command-line arguments.

    ``final`` reproduces the long-sequence final run. ``short_then_long`` first
    fits electrical dynamics and then the slower thermal dynamics.
    """
    if args.stage == "final":
        return [("final_trainlong", TRAIN_DATA_DIR, args.epochs)]
    if args.stage == "short":
        return [("short", TRAIN_SHORT_DIR, args.epochs)]
    if args.stage == "long":
        return [("long", TRAIN_LONG_DIR, args.epochs)]
    short_epochs = args.short_epochs if args.short_epochs is not None else args.epochs
    long_epochs = args.long_epochs if args.long_epochs is not None else args.epochs
    return [("short", TRAIN_SHORT_DIR, short_epochs), ("long", TRAIN_LONG_DIR, long_epochs)]


def main():
    args = parse_args()
    random.seed(args.seed)
    tf.random.set_seed(args.seed)

    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = build_battery_penn_model()
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)
    constants = get_battery_constants()

    history_path = LOG_OUTPUT_DIR / f"{args.save_prefix}_history.csv"
    with history_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "file", "total_loss", "loss_voltage", "loss_temperature", "loss_outlet", "loss_soc"],
        )
        writer.writeheader()

        global_epoch = 0
        for stage_name, data_dir, epochs in _stage_plan(args):
            train_files = list_csv_files(data_dir, args.max_train_files)
            if not train_files:
                raise FileNotFoundError(f"No training CSV files found in: {data_dir}")
            write_file_list(
                train_files,
                LOG_OUTPUT_DIR / f"train_files_{stage_name}.txt",
                REPOSITORY_ROOT,
            )

            for epoch in range(1, epochs + 1):
                global_epoch += 1
                random.shuffle(train_files)
                pbar = tqdm(train_files, desc=f"{stage_name} Epoch {epoch}/{epochs}")
                epoch_losses = []
                for file_path in pbar:
                    sequence = read_sequence_tensor(file_path)
                    losses = train_on_sequence(model, sequence, constants, optimizer, max_steps=args.max_steps_per_file)
                    epoch_losses.append(losses["total_loss"])
                    writer.writerow({"epoch": global_epoch, "file": f"{stage_name}/{file_path.name}", **losses})
                    pbar.set_postfix({"loss": f"{losses['total_loss']:.4f}"})
                f.flush()
                mean_loss = sum(epoch_losses) / max(1, len(epoch_losses))
                print(f"{stage_name} epoch {epoch} mean loss: {mean_loss:.6f}")

    final_model_path = MODEL_OUTPUT_DIR / f"{args.save_prefix}_final.keras"
    model.save(final_model_path)
    print(f"Training complete. Model saved to: {final_model_path}")
    print(f"Training history saved to: {history_path}")


if __name__ == "__main__":
    main()
