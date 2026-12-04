"""Fine-tune a YOLOv8n detector and score the held-out FLIR test split."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import torch
import ultralytics
from ultralytics import YOLO

from .data import CLASSES, read_manifest, write_json
from .device import resolve_device

IMAGE_SIZE = 384
EPOCHS = 8
BATCH_SIZE = 16
SEED = 7


def dataset_spec(data_dir, output):
    manifest = read_manifest(data_dir)
    if tuple(manifest["classes"]) != CLASSES:
        raise ValueError("Unexpected classes in the prepared dataset.")
    spec = output / "dataset.yaml"
    # JSON is a valid YAML representation and safely handles Windows paths.
    write_json(spec, {
        "path": data_dir.resolve().as_posix(),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(CLASSES)),
    })
    return spec


def train(data_dir, output, model, epochs, batch, imgsz, device, seed, workers):
    output = output.resolve()
    if (output / "train").exists():
        raise FileExistsError(f"Choose a fresh training output directory: {output / 'train'}")
    spec = dataset_spec(data_dir, output)
    detector = YOLO(model)
    detector.train(
        data=str(spec), epochs=epochs, batch=batch, imgsz=imgsz, device=device,
        project=str(output), name="train", seed=seed, workers=workers, deterministic=True,
        freeze=10, amp=False, plots=False, save=True, optimizer="AdamW", lr0=0.001,
        cos_lr=True, warmup_epochs=1.0, mosaic=0.4, close_mosaic=2,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.15, translate=0.08, scale=0.35,
    )
    train_csv = output / "train" / "results.csv"
    if not (output / "train" / "weights" / "best.pt").is_file() or not train_csv.is_file():
        raise RuntimeError("Training finished without a checkpoint or training metrics.")
    plot_training(train_csv, output)


def plot_training(train_csv, output):
    with train_csv.open(encoding="utf-8", newline="") as file:
        rows = [{key.strip(): float(value) for key, value in row.items()}
                for row in csv.DictReader(file)]
    fig, axis = plt.subplots(figsize=(7.4, 4), layout="constrained")
    for metric, color, label in [
        ("metrics/mAP50(B)", "#087f74", "mAP50"),
        ("metrics/mAP50-95(B)", "#527599", "mAP50–95"),
    ]:
        axis.plot([int(row["epoch"]) for row in rows], [row[metric] for row in rows],
                  marker="o", color=color, lw=2.2, label=label)
    axis.set(title="YOLOv8n learning curve on the internal validation split",
             xlabel="Epoch", ylabel="Mean average precision", ylim=(0, 1),
             xticks=[int(row["epoch"]) for row in rows])
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    fig.savefig(output / "detection_learning_curve.png", dpi=170)
    plt.close(fig)


def evaluate(data_dir, output, weights, batch, imgsz, device, workers):
    output = output.resolve()
    frames = read_manifest(data_dir)["splits"]["test"]
    spec = dataset_spec(data_dir, output)
    detector = YOLO(str(weights))
    scored = detector.val(
        data=str(spec), split="test", imgsz=imgsz, batch=batch, device=device,
        conf=0.001, iou=0.7, workers=workers, plots=False,
        project=str(output), name="test", exist_ok=True,
    )
    box = scored.box
    by_class = {
        CLASSES[class_index]: {
            "ap50": float(box.ap50[i]),
            "ap50_95": float(box.ap[i]),
            "precision": float(box.p[i]),
            "recall": float(box.r[i]),
            "test_instances": int(sum(
                obj["class_id"] == class_index for frame in frames for obj in frame["objects"]
            )),
        }
        for i, class_index in enumerate(box.ap_class_index)
    }
    if set(by_class) != set(CLASSES):
        raise ValueError("The test split must contain annotations for all project classes.")
    stats = {
        "model": "YOLOv8n",
        "checkpoint": weights.name,
        "test_split": "FLIR-Aligned published validation",
        "test_frames": len(frames),
        "image_size": imgsz,
        "device": device,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class": by_class,
    }
    write_json(output / "detection_metrics.json", stats)
    print(f"Held-out test mAP50 {box.map50:.2%}, mAP50–95 {box.map:.2%}")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    fit = subcommands.add_parser("train")
    score = subcommands.add_parser("evaluate")
    for subcommand in (fit, score):
        subcommand.add_argument("--data", type=Path, default=Path("data/flir"))
        subcommand.add_argument("--output", type=Path, default=Path("runs/detector"))
        subcommand.add_argument("--batch", type=int, default=BATCH_SIZE)
        subcommand.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
        subcommand.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
        subcommand.add_argument("--workers", type=int, default=0)
    fit.add_argument("--model", default="yolov8n.pt")
    fit.add_argument("--epochs", type=int, default=EPOCHS)
    fit.add_argument("--seed", type=int, default=SEED)
    score.add_argument("--weights", type=Path, default=Path("runs/detector/train/weights/best.pt"))
    args = parser.parse_args()
    device = resolve_device(args.device)
    if args.command == "train":
        train(args.data, args.output, args.model, args.epochs, args.batch, args.imgsz,
              device, args.seed, args.workers)
    else:
        evaluate(args.data, args.output, args.weights, args.batch, args.imgsz, device, args.workers)


if __name__ == "__main__":
    main()
