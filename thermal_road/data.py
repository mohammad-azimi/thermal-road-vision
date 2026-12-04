"""Prepare thermal frames and boxes from the published FLIR-Aligned ZIP."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
from xml.etree import ElementTree
from zipfile import ZipFile

from PIL import Image

CLASSES = ("person", "car", "bicycle")
DATASET = "FLIR-Aligned (Zhang et al.)"
GROUP_SIZE = 64
GUARD_FRAMES = 8
NEAR_DUPLICATE_BITS = 4


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_manifest(data_dir):
    return json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))


def read_split(archive, name):
    keys = archive.read(f"align/align_{name}.txt").decode("utf-8").split()
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate frame IDs in the published {name} split.")
    return sorted(keys, key=frame_number)


def frame_number(key):
    return int(key.split("_")[1])


def near_validation_group(key, validation_groups):
    index = frame_number(key)
    first = (index - GUARD_FRAMES) // GROUP_SIZE
    last = (index + GUARD_FRAMES) // GROUP_SIZE
    return any(group in validation_groups for group in range(first, last + 1))


def difference_hash(image):
    pixels = image.resize((17, 16), Image.Resampling.BILINEAR).tobytes()
    code = 0
    for offset in range(0, len(pixels), 17):
        for column in range(16):
            code = (code << 1) | (pixels[offset + column] > pixels[offset + column + 1])
    return code


def read_boxes(archive, key, width, height):
    xml = archive.read(f"align/Annotations/{key}.xml")
    root = ElementTree.fromstring(xml)
    size = int(root.findtext("size/width")), int(root.findtext("size/height"))
    if size != (width, height):
        raise ValueError(f"Image and annotation dimensions differ for {key}.")
    objects, seen = [], set()
    duplicates = 0
    for obj in root.findall("object"):
        label = obj.findtext("name")
        if label not in CLASSES:
            continue
        x1, y1, x2, y2 = (
            int(obj.findtext(f"bndbox/{field}"))
            for field in ("xmin", "ymin", "xmax", "ymax")
        )
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x1 < x2 and y1 < y2:
            class_id = CLASSES.index(label)
            signature = (class_id, x1, y1, x2, y2)
            if signature in seen:
                duplicates += 1
                continue
            seen.add(signature)
            objects.append({"class_id": class_id, "xyxy": [x1, y1, x2, y2]})
    return objects, duplicates


def yolo_line(obj, width, height):
    x1, y1, x2, y2 = obj["xyxy"]
    values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
              (x2 - x1) / width, (y2 - y1) / height)
    return f"{obj['class_id']} " + " ".join(f"{value:.8f}" for value in values)


def export_split(archive, destination, name, candidates, limit, other_exact, other_hashes):
    image_dir = destination / "images" / name
    label_dir = destination / "labels" / name
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    rows, hashes, exact = [], [], set()
    overlap, duplicate_boxes = 0, 0
    for key in candidates:
        jpeg = archive.read(f"align/JPEGImages/{key}.jpeg")
        digest = hashlib.sha256(jpeg).digest()
        with Image.open(io.BytesIO(jpeg)) as image:
            if image.mode != "L":
                raise ValueError(f"Expected a single-channel thermal JPEG for {key}.")
            width, height = image.size
            signature = difference_hash(image)
        if digest in other_exact or any(
            (signature ^ existing).bit_count() <= NEAR_DUPLICATE_BITS
            for existing in other_hashes
        ):
            overlap += 1
            continue
        objects, duplicates = read_boxes(archive, key, width, height)
        duplicate_boxes += duplicates
        image_path = image_dir / f"{key}.jpeg"
        image_path.write_bytes(jpeg)
        lines = [yolo_line(obj, width, height) for obj in objects]
        (label_dir / f"{key}.txt").write_text(
            "".join(line + "\n" for line in lines), encoding="utf-8"
        )
        rows.append({"frame": key, "image": image_path.relative_to(destination).as_posix(),
                     "objects": objects})
        exact.add(digest)
        hashes.append(signature)
        if limit and len(rows) == limit:
            break
    if not rows or (limit and len(rows) < limit):
        raise ValueError(f"Too few eligible frames in {name}: {len(rows)}.")
    other_exact.update(exact)
    other_hashes.extend(hashes)
    counts = Counter(obj["class_id"] for row in rows for obj in row["objects"])
    info = {"frames": len(rows), "boxes": {c: counts[i] for i, c in enumerate(CLASSES)},
            "duplicate_boxes_removed": duplicate_boxes, "cross_split_duplicates_skipped": overlap}
    print(f"{name}: {info}", flush=True)
    return sorted(rows, key=lambda row: row["frame"]), info


def prepare(archive_path, destination, train_images=1024, validation_blocks=8, seed=42):
    if train_images < 1 or validation_blocks < 1:
        raise ValueError("Training frame and validation block counts must be positive.")
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp, ZipFile(archive_path) as archive:
        staging = Path(temp) / destination.name
        train_source = read_split(archive, "train")
        test_source = read_split(archive, "validation")
        if set(train_source).intersection(test_source):
            raise ValueError("Published train and validation files share frame IDs.")
        groups = sorted({frame_number(key) // GROUP_SIZE for key in train_source})
        validation_groups = set(rng.sample(groups, validation_blocks))
        val_source = [key for key in train_source if frame_number(key) // GROUP_SIZE in validation_groups]
        candidates = [key for key in train_source if not near_validation_group(key, validation_groups)]
        rng.shuffle(candidates)
        stats = {"dataset": DATASET, "seed": seed, "classes": list(CLASSES),
                 "validation_frame_id_blocks": sorted(validation_groups),
                 "validation_block_width": GROUP_SIZE, "validation_guard_ids": GUARD_FRAMES,
                 "near_duplicate_max_dhash_distance": NEAR_DUPLICATE_BITS, "splits": {}}
        splits = {}
        exact, hashes = set(), []
        for name, keys, limit in (
            ("test", test_source, None), ("val", val_source, None),
            ("train", candidates, train_images),
        ):
            splits[name], stats["splits"][name] = export_split(
                archive, staging, name, keys, limit, exact, hashes
            )
        write_json(staging / "manifest.json", {"classes": CLASSES, "splits": splits})
        write_json(staging / "dataset_summary.json", stats)
        staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/flir"))
    parser.add_argument("--train-images", type=int, default=1024)
    parser.add_argument("--validation-blocks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.archive, args.output, args.train_images, args.validation_blocks, args.seed)


if __name__ == "__main__":
    main()
