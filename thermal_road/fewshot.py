"""Compare HOG and frozen ResNet-18 for few-shot thermal crop classification."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits
import torch
from torchvision.models import ResNet18_Weights, resnet18

from .data import CLASSES, read_manifest, write_json
from .device import resolve_device

SHOT_COUNTS = (1, 5, 10)
EXTRACTORS = ("hog", "resnet18")
EXTRACTOR_NAMES = {"hog": "HOG", "resnet18": "Frozen ResNet-18"}
COLORS = {"hog": "#527599", "resnet18": "#087f74"}
CROP_SIZE = 128
MIN_CROP_SIDE = 12


def crop_pixels(image, xyxy):
    """Keep the aspect ratio and fill the remaining area with edge pixels."""
    crop = ImageOps.contain(image.crop(tuple(xyxy)).convert("L"),
                           (CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR)
    pixels = np.asarray(crop)
    extra_y, extra_x = CROP_SIZE - crop.height, CROP_SIZE - crop.width
    return np.pad(pixels, ((extra_y // 2, extra_y - extra_y // 2),
                           (extra_x // 2, extra_x - extra_x // 2)), mode="edge")


def unit_rows(features):
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-12)


class ResNetFeatures:
    def __init__(self, device):
        self.device = torch.device(device)
        self.model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.model.fc = torch.nn.Identity()
        self.model.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]

    @torch.inference_mode()
    def __call__(self, pixels):
        tensor = torch.from_numpy(pixels).to(self.device, dtype=torch.float32)
        tensor = tensor[:, None] / 255.0
        features = self.model((tensor - self.mean) / self.std)
        return unit_rows(features.cpu().numpy())


def hog_features(hog, pixels):
    return unit_rows(np.stack([hog.compute(crop).reshape(-1) for crop in pixels]))


def eligible_crops(data_dir, frames, min_side):
    for frame in frames:
        with Image.open(data_dir / frame["image"]) as image:
            for index, obj in enumerate(frame["objects"]):
                x1, y1, x2, y2 = obj["xyxy"]
                if min(x2 - x1, y2 - y1) >= min_side:
                    yield crop_pixels(image, obj["xyxy"]), obj["class_id"], frame["frame"], index


def encode_split(data_dir, frames, min_side, batch_size, resnet):
    hog = cv2.HOGDescriptor((CROP_SIZE, CROP_SIZE), (32, 32), (16, 16), (16, 16), 9)
    features = {key: [] for key in EXTRACTORS}
    batch, labels, frame_ids, object_ids = [], [], [], []

    def encode():
        array = np.stack(batch)
        features["hog"].append(hog_features(hog, array))
        features["resnet18"].append(resnet(array))
        batch.clear()

    for pixels, label, frame, obj in eligible_crops(data_dir, frames, min_side):
        batch.append(pixels)
        labels.append(label)
        frame_ids.append(frame)
        object_ids.append(obj)
        if len(batch) == batch_size:
            encode()
    if batch:
        encode()
    if not labels:
        raise ValueError("No eligible object crops.")
    return ({key: np.concatenate(chunks) for key, chunks in features.items()},
            np.asarray(labels), frame_ids, object_ids)


def support_frames(labels, frame_ids):
    pools = [defaultdict(list) for _ in CLASSES]
    for index, (label, frame) in enumerate(zip(labels, frame_ids, strict=True)):
        pools[label][frame].append(index)
    return [list(pool.values()) for pool in pools]


def draw_support(pools, rng, count):
    return np.asarray([[rng.choice(pool[i]) for i in rng.choice(len(pool), count, replace=False)]
                       for pool in pools])


def class_prototypes(features, support):
    return unit_rows(features[support].mean(axis=1))


def confusion(labels, predictions):
    return np.bincount(labels * len(CLASSES) + predictions, minlength=len(CLASSES) ** 2).reshape(
        len(CLASSES), len(CLASSES)
    )


def metrics(matrix):
    hits = np.diag(matrix)
    counts = matrix.sum(axis=1)
    f1 = 2 * hits / np.maximum(counts + matrix.sum(axis=0), 1)
    return {"accuracy": float(hits.sum() / matrix.sum()),
            "balanced_accuracy": float((hits / counts).mean()), "macro_f1": float(f1.mean())}


def class_counts(labels):
    return {name: int((labels == i).sum()) for i, name in enumerate(CLASSES)}


def plot_results(summary, confusions, output):
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for name in EXTRACTORS:
        mean = np.array([summary[name][str(k)]["balanced_accuracy"]["mean"] for k in SHOT_COUNTS])
        std = np.array([summary[name][str(k)]["balanced_accuracy"]["sd"] for k in SHOT_COUNTS])
        axis.plot(SHOT_COUNTS, mean, marker="o", lw=2.5, color=COLORS[name],
                  label=EXTRACTOR_NAMES[name])
        axis.fill_between(SHOT_COUNTS, mean - std, mean + std, color=COLORS[name], alpha=0.15)
    axis.axhline(1 / len(CLASSES), lw=1, color="#758594", ls=":", label="Three-class chance")
    axis.set(title="Few-shot classification on held-out thermal crops",
             xlabel="Labeled examples per class", ylabel="Balanced accuracy",
             xticks=SHOT_COUNTS, ylim=(0.28, 1.01))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right")
    fig.savefig(output / "fewshot_accuracy.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0), layout="constrained")
    for axis, name in zip(axes, EXTRACTORS, strict=True):
        matrix = confusions[name, max(SHOT_COUNTS)]
        rates = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(rates, vmin=0, vmax=1, cmap="Blues")
        for i, j in np.ndindex(rates.shape):
            axis.text(j, i, f"{rates[i, j]:.0%}", ha="center", va="center",
                      color="white" if rates[i, j] > 0.55 else "#183047")
        axis.set(title=EXTRACTOR_NAMES[name], xlabel="Predicted class",
                 xticks=range(len(CLASSES)), xticklabels=CLASSES,
                 yticks=range(len(CLASSES)), yticklabels=CLASSES)
    axes[0].set_ylabel("Reference class")
    fig.suptitle("10-shot classification errors across support draws")
    fig.savefig(output / "fewshot_confusion.png", dpi=170)
    plt.close(fig)


def run(data_dir, output, episodes=30, seed=7, min_side=MIN_CROP_SIDE, batch_size=64, device="cpu"):
    if episodes < 2 or min_side < 1 or batch_size < 1:
        raise ValueError("Use at least two support draws and positive crop and batch sizes.")
    output.mkdir(parents=True, exist_ok=True)
    frames = read_manifest(data_dir)["splits"]
    resnet = ResNetFeatures(device)
    support_x, support_y, support_ids, object_ids = encode_split(
        data_dir, frames["train"], min_side, batch_size, resnet
    )
    print(f"Support pool: {class_counts(support_y)}", flush=True)
    test_x, test_y, test_ids, _ = encode_split(data_dir, frames["test"], min_side, batch_size, resnet)
    print(f"Test crops: {class_counts(test_y)}", flush=True)
    if set(support_ids).intersection(test_ids):
        raise ValueError("Support and test sets share a source frame.")
    if set(test_y) != set(range(len(CLASSES))):
        raise ValueError("Each class needs eligible test crops.")
    pools = support_frames(support_y, support_ids)
    if min(map(len, pools)) < max(SHOT_COUNTS):
        raise ValueError("Too few unique support frames for the largest shot count.")

    rng = np.random.default_rng(seed)
    rows = []
    confusions = {(name, k): np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
                  for name in EXTRACTORS for k in SHOT_COUNTS}
    with threadpool_limits(limits=2):
        for episode in range(episodes):
            support = draw_support(pools, rng, max(SHOT_COUNTS))
            if episode == 0:
                np.savez_compressed(output / "demo_prototypes.npz",
                                    prototypes=class_prototypes(support_x["resnet18"], support),
                                    classes=np.array(CLASSES), shots=max(SHOT_COUNTS),
                                    min_side=min_side)
                write_json(output / "demo_support.json", {
                    name: [{"frame": support_ids[i], "object_index": object_ids[i]} for i in indices]
                    for name, indices in zip(CLASSES, support, strict=True)
                })
            for k in SHOT_COUNTS:
                for name in EXTRACTORS:
                    prototypes = class_prototypes(support_x[name], support[:, :k])
                    predicted = (test_x[name] @ prototypes.T).argmax(axis=1)
                    matrix = confusion(test_y, predicted)
                    confusions[name, k] += matrix
                    rows.append({"episode": episode, "shots": k, "extractor": name,
                                 **metrics(matrix)})

    summary = {}
    for name in EXTRACTORS:
        summary[name] = {}
        for k in SHOT_COUNTS:
            selected = [row for row in rows if row["extractor"] == name and row["shots"] == k]
            scores = {}
            for key in ("accuracy", "balanced_accuracy", "macro_f1"):
                values = np.array([row[key] for row in selected])
                scores[key] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}
            summary[name][str(k)] = scores
    with (output / "episode_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"classes": CLASSES, "shot_counts": SHOT_COUNTS, "seed": seed, "support_draws": episodes,
              "min_crop_side_pixels": min_side, "encoder_input_pixels": CROP_SIZE,
              "support_crop_counts": class_counts(support_y),
              "test_crop_counts": class_counts(test_y), "test_frames_with_eligible_crops": len(set(test_ids)),
              "test_frames": len(frames["test"]), "metrics": summary}
    write_json(output / "fewshot_summary.json", report)
    plot_results(summary, confusions, output)
    for name in EXTRACTORS:
        for k in SHOT_COUNTS:
            values = summary[name][str(k)]["balanced_accuracy"]
            print(f"{EXTRACTOR_NAMES[name]}, {k:2d}-shot: {values['mean']:.2%} ± {values['sd']:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/flir"))
    parser.add_argument("--output", type=Path, default=Path("runs/fewshot"))
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--min-side", type=int, default=MIN_CROP_SIDE)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    run(args.data, args.output, args.episodes, args.seed, args.min_side, args.batch, resolve_device(args.device))


if __name__ == "__main__":
    main()
