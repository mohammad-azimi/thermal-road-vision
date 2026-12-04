"""Draw detector and few-shot predictions for one thermal frame."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from ultralytics import YOLO

from .data import CLASSES, read_manifest, write_json
from .detector import IMAGE_SIZE
from .device import resolve_device
from .fewshot import ResNetFeatures, crop_pixels

CLASS_COLORS = ("#ffae43", "#63ceff", "#83e1a3")


def clipped_box(coords, width, height):
    x1, y1, x2, y2 = (round(value) for value in coords)
    return [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]


def infer(detector, image_path, image, encoder, prototypes, min_side, imgsz, device, confidence):
    [result] = detector.predict(
        source=str(image_path), imgsz=imgsz, device=device, conf=confidence,
        agnostic_nms=True, max_det=30, verbose=False,
    )
    coordinates = result.boxes.xyxy.cpu().tolist()
    predictions, eligible = [], []
    for coords, cls, conf in zip(coordinates, result.boxes.cls.tolist(),
                               result.boxes.conf.tolist(), strict=True):
        x1, y1, x2, y2 = clipped_box(coords, image.width, image.height)
        if x1 >= x2 or y1 >= y2:
            continue
        if min(x2 - x1, y2 - y1) >= min_side:
            eligible.append(len(predictions))
        predictions.append({"xyxy": [x1, y1, x2, y2], "detector_class": int(cls),
                            "detector_confidence": conf, "fewshot_class": None,
                            "fewshot_similarity": None})
    if eligible:
        pixels = np.stack([crop_pixels(image, predictions[i]["xyxy"]) for i in eligible])
        similarities = encoder(pixels) @ prototypes.T
        for i, scores in zip(eligible, similarities, strict=True):
            cls = int(scores.argmax())
            predictions[i]["fewshot_class"] = cls
            predictions[i]["fewshot_similarity"] = float(scores[cls])
    return predictions


def overlay(image, annotations):
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=13)
    labels = []
    for cls, coords, label in annotations:
        color = CLASS_COLORS[cls] if cls is not None else "#d7dce0"
        x1, y1, _, y2 = coords
        draw.rectangle(coords, outline=color, width=2)
        text_width = round(draw.textlength(label, font=font)) + 8
        left = max(0, min(x1, image.width - text_width))
        proposed = (y1 - 17, y1 - 35, y1 - 53, y2 + 1)
        candidates = [max(0, min(image.height - 17, top)) for top in proposed]
        for top in candidates:
            bounds = (left, top, left + text_width, top + 16)
            if all(bounds[2] < x or right < left or bounds[3] < y or bottom < top
                   for (x, y, right, bottom), _, _ in labels):
                labels.append((bounds, label, color))
                break
    for bounds, label, color in labels:
        left, top, _, _ = bounds
        draw.rectangle(bounds, fill="#10212a")
        draw.text((left + 4, top + 1), label, fill=color, font=font)
    return canvas


def labeled_panel(image, reference, predictions, shots):
    panels = []
    if reference is not None:
        panels.append(("Reference boxes", overlay(image, [
            (obj["class_id"], obj["xyxy"], CLASSES[obj["class_id"]]) for obj in reference
        ])))
    panels.append(("YOLOv8n detections", overlay(image, [
        (row["detector_class"], row["xyxy"],
         f"{CLASSES[row['detector_class']]} {row['detector_confidence']:.2f}")
        for row in predictions
    ])))
    labels = []
    for row in predictions:
        cls = row["fewshot_class"]
        name = f"{CLASSES[cls]} {row['fewshot_similarity']:.2f}" if cls is not None else "Below crop cutoff"
        labels.append((cls, row["xyxy"], name))
    panels.append((f"{shots}-shot labels on YOLO boxes", overlay(image, labels)))
    gap, heading = 12, 39
    canvas = Image.new("RGB", (len(panels) * (image.width + gap) + gap, image.height + heading + gap),
                       "#122431")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=21)
    for index, (title, panel) in enumerate(panels):
        left = gap + index * (image.width + gap)
        draw.text((left, 8), title, font=font, fill="#ffffff")
        canvas.paste(panel, (left, heading))
    return canvas


def find_reference(data_dir, image_path):
    if data_dir is None:
        return None
    for frame in read_manifest(data_dir)["splits"]["test"]:
        if (data_dir / frame["image"]).resolve() == image_path.resolve():
            return frame["objects"]
    raise ValueError(f"{image_path} is not a test frame in {data_dir}.")


def run(image_path, weights, prototypes_path, output, data_dir, imgsz, device, confidence):
    if not weights.is_file():
        raise FileNotFoundError(f"Detector checkpoint not found: {weights}")
    if not 0 < confidence <= 1:
        raise ValueError("Detector confidence must be in (0, 1].")
    with np.load(prototypes_path, allow_pickle=False) as inputs:
        if tuple(inputs["classes"]) != CLASSES:
            raise ValueError("The prototype file uses a different class ordering.")
        prototypes, min_side, shots = inputs["prototypes"], int(inputs["min_side"]), int(inputs["shots"])
    detector = YOLO(str(weights))
    if tuple(detector.names[i] for i in range(len(CLASSES))) != CLASSES:
        raise ValueError("The detector checkpoint uses a different class ordering.")
    encoder = ResNetFeatures(device)
    with Image.open(image_path) as source:
        image = source.convert("L")
    reference = find_reference(data_dir, image_path)
    predictions = infer(detector, image_path, image, encoder, prototypes, min_side, imgsz, device, confidence)
    output.parent.mkdir(parents=True, exist_ok=True)
    labeled_panel(image, reference, predictions, shots).save(output)
    write_json(output.with_suffix(".json"), {
        "image": image_path.name, "classes": CLASSES, "detector_confidence_threshold": confidence,
        "fewshot_shots": shots, "fewshot_score": "cosine similarity", "predictions": predictions
    })
    print(f"Rendered {len(predictions)} detections to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--weights", type=Path, default=Path("runs/detector/train/weights/best.pt"))
    parser.add_argument("--prototypes", type=Path, default=Path("runs/fewshot/demo_prototypes.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/demo/thermal_demo.png"))
    parser.add_argument("--data", type=Path, help="Prepared dataset for showing the reference boxes")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    torch.set_num_threads(6)
    run(args.image, args.weights, args.prototypes, args.output, args.data, args.imgsz,
        resolve_device(args.device), args.conf)


if __name__ == "__main__":
    main()
