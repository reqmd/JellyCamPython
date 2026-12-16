# -*- coding: cp1251 -*-
"""Prepare grain crops for training from line-scan photos on a cyan background."""

import argparse
import csv
import hashlib
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
CLOSE_KERNEL = np.ones((3, 3), np.uint8)


@dataclass
class Grain:
    source: str
    label: str
    frame: int
    index: int
    x: int
    y: int
    width: int
    height: int
    area: int
    solidity: float
    aspect: float
    rgb: tuple
    hue: float
    saturation: float
    lab: tuple
    crop: np.ndarray
    flags: list = field(default_factory=list)


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"не читается изображение {path}")
    return image


def cyan_band(background):
    blue, green, red = background.T
    cyan = (blue >= 220) & (green >= 205) & (blue - red >= 35)
    # Bridge narrow dark columns without including the transition to the side walls.
    cyan = cv2.morphologyEx(cyan[None].astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((1, 9), np.uint8))[0]
    edges = np.flatnonzero(np.diff(np.r_[False, cyan.astype(bool), False]))
    spans = list(zip(edges[::2], edges[1::2]))
    left, right = max(spans, key=lambda span: span[1] - span[0], default=(0, 0))
    if right - left < 32:
        raise ValueError("бирюзовое рабочее поле не найдено, задайте --band LEFT RIGHT")
    return int(left), int(right)


def grain_color(pixels, mask):
    padded = np.pad(mask, 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    core = distance >= max(2, float(np.median(distance[mask != 0])))
    median = np.median(pixels[core if core.any() else mask != 0], axis=0)
    value = median.astype(np.float32).reshape(1, 1, 3) / 255
    hue, saturation, _ = cv2.cvtColor(value, cv2.COLOR_BGR2HSV)[0, 0]
    lab = cv2.cvtColor(value, cv2.COLOR_BGR2LAB)[0, 0]
    return tuple(float(v) for v in median[::-1]), float(hue), float(saturation), tuple(float(v) for v in lab)


def extract_grains(image, source, label, frame, band, min_area, min_solidity):
    background = np.median(image, axis=0).astype(np.int16)
    left, right = band if band is not None else cyan_band(background)
    if not 0 <= left < right <= image.shape[1]:
        raise ValueError(f"{source}: --band должен лежать внутри ширины {image.shape[1]}")
    roi = image[:, left:right]
    bg = background[left:right]
    hit = ((bg[:, 0] - roi[..., 0] >= 35) & (bg[:, 1] - roi[..., 1] >= 22)).astype(np.uint8)
    hit = cv2.morphologyEx(hit, cv2.MORPH_OPEN, OPEN_KERNEL)
    hit = cv2.morphologyEx(hit, cv2.MORPH_CLOSE, CLOSE_KERNEL)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(hit, connectivity=8)
    # Scan order is explicit for stable names across OpenCV builds.
    order = sorted(range(1, len(stats)), key=lambda i: (stats[i, 1], stats[i, 0]))
    grains = []
    for index, component in enumerate(order, start=1):
        x, y, width, height, _ = (int(v) for v in stats[component])
        window = np.s_[y:y + height, x:x + width]
        mask = (labels[window] == component).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = cv2.drawContours(np.zeros_like(mask), contours, -1, 1, cv2.FILLED)
        points = np.column_stack(np.nonzero(filled)[::-1]).astype(np.int32)
        hull = cv2.fillConvexPoly(np.zeros_like(mask), cv2.convexHull(points), 1)
        area = len(points)
        solidity = area / int(hull.sum())
        sides = sorted(cv2.minAreaRect(points)[1])
        aspect = (sides[1] + 1) / (sides[0] + 1)
        pixels = roi[window]
        rgb, hue, saturation, lab = grain_color(pixels, filled)
        crop = cv2.copyTo(pixels, filled)
        grain = Grain(source, label, frame, index, x + left, y, width, height, area,
                      solidity, aspect, rgb, hue, saturation, lab, crop)
        if area < min_area:
            grain.flags.append("small_area")
        if x <= 1 or y <= 1 or x + width >= roi.shape[1] - 1 or y + height >= roi.shape[0] - 1:
            grain.flags.append("border")
        if solidity < min_solidity:
            grain.flags.append("irregular_shape")
        grains.append(grain)
    return grains, (left, right)


def outside_fences(values, baseline, scale, tolerance):
    q1, q3 = np.percentile(baseline, (25, 75), axis=0)
    width = np.maximum(scale * (q3 - q1), tolerance)
    return ((values < q1 - width) | (values > q3 + width)).any(axis=1)


def flag_statistical_outliers(grains, scale, frame_splits):
    classes = defaultdict(list)
    for grain in grains:
        classes[grain.label].append(grain)
    for group in classes.values():
        reference = [g for g in group if not g.flags and frame_splits[g.frame] == "train"]
        if len(reference) < 20:
            continue
        # Class-specific outer Tukey fences. Brightness and chromaticity are
        # examined together, while the shape filter keeps naturally long grains.
        sizes = np.array([[g.area] for g in group])
        typical_sizes = np.array([[g.area] for g in reference])
        colors = np.array([g.lab for g in group])
        typical_colors = np.array([g.lab for g in reference])
        bad_size = outside_fences(sizes, typical_sizes, scale, tolerance=30)
        bad_color = outside_fences(colors, typical_colors, scale, tolerance=3)
        typical_hues = [g.hue for g in reference if g.saturation >= .12]
        if len(typical_hues) >= 20:
            angle = np.degrees(np.angle(np.exp(1j * np.radians(typical_hues)).mean()))
            hues = (np.array([g.hue for g in group]) - angle + 180) % 360 - 180
            typical_hues = (np.array(typical_hues) - angle + 180) % 360 - 180
            unusual_hue = outside_fences(hues[:, None], typical_hues[:, None], scale, tolerance=12)
            bad_color |= unusual_hue & np.array([g.saturation >= .12 for g in group])
        for g, size_flag, color_flag in zip(group, bad_size, bad_color):
            if size_flag:
                g.flags.append("size_outlier")
            if color_flag:
                g.flags.append("color_outlier")


def read_sources(source, band, min_area, min_solidity):
    grains, images, seen = [], [], {}
    paths = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"нет изображений в {source}")
    for path in paths:
        name = path.relative_to(source).as_posix()
        prefix, separator, _ = path.stem.partition("_")
        if not separator or not prefix.strip() or prefix.startswith("."):
            raise ValueError(f"{name}: ожидается имя вида КЛАСС_СНИМОК")
        label = prefix.strip().casefold()
        image = read_image(path)
        digest = (image.shape, hashlib.sha256(image).digest())
        if digest in seen:
            first = seen[digest]
            if first["class"] != label:
                raise ValueError(f"{name} и {first['source']}: одинаковые пиксели с разными классами")
            images.append(dict(source=name, **{"class": label}, frame=first["frame"],
                               duplicate_of=first["source"], x0=first["x0"], x1=first["x1"],
                               objects=0))
            continue
        frame = len(seen) + 1
        found, (left, right) = extract_grains(image, name, label, frame, band, min_area, min_solidity)
        record = dict(source=name, **{"class": label}, frame=frame, duplicate_of="",
                      x0=left, x1=right, objects=len(found))
        grains.extend(found)
        images.append(record)
        seen[digest] = record
    return grains, images


def split_frames(grains, images, test_fraction, holdout_pattern):
    labels = sorted({row["class"] for row in images})
    width = len(str(len(labels) - 1))
    class_ids = {label: f"{index:0{width}d}" for index, label in enumerate(labels)}
    usable_frames = defaultdict(set)
    for grain in grains:
        if not grain.flags:
            usable_frames[grain.label].add(grain.frame)

    holdout_frames = {
        row["frame"] for row in images if holdout_pattern and fnmatchcase(row["source"], holdout_pattern)
    }
    frame_splits = {}
    rng = random.Random(42)
    for label in labels:
        candidates = usable_frames[label]
        holdout = candidates & holdout_frames
        remaining = sorted(candidates - holdout)
        if holdout_pattern and not holdout:
            raise ValueError(f"класс {label}: шаблон --holdout-pattern не нашёл подходящих кадров")
        if not remaining:
            raise ValueError(f"класс {label}: нет подходящих кадров для train")
        if test_fraction and len(remaining) < 2:
            raise ValueError(f"класс {label}: для train и test нужно хотя бы два подходящих кадра. "
                             "Для выгрузки без test задайте --test-fraction 0")

        test_count = 0
        if test_fraction:
            test_count = round(len(remaining) * test_fraction)
            test_count = max(1, min(len(remaining) - 1, test_count))
        validation = set(rng.sample(remaining, test_count))
        for frame in remaining:
            frame_splits[frame] = "test" if frame in validation else "train"
        for frame in holdout:
            frame_splits[frame] = "holdout"
    return class_ids, frame_splits


def write_csv(path, columns, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def export(output, grains, images, class_ids, frame_splits):
    output.mkdir(parents=True, exist_ok=True)
    mapping = ''.join(f"{class_id} {label}\n" for label, class_id in class_ids.items())
    (output / "classes.txt").write_text(mapping, encoding="utf-8")
    records = []
    for g in grains:
        class_id = class_ids[g.label]
        split = "review" if g.flags else frame_splits[g.frame]
        target = Path("review", g.flags[0], g.label) if g.flags else Path(split, class_id)
        relative = target / f"{g.frame:03d}_{g.index:03d}.png"
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", g.crop)
        if not ok:
            raise ValueError(f"не удалось сохранить {destination}")
        encoded.tofile(destination)
        records.append(dict(
            source=g.source, **{"class": g.label}, class_id=class_id, split=split,
            frame=g.frame, index=g.index, x=g.x, y=g.y,
            width=g.width, height=g.height, area=g.area, solidity=g.solidity, aspect=g.aspect,
            r=g.rgb[0], g=g.rgb[1], b=g.rgb[2], hue=g.hue, saturation=g.saturation,
            lab_l=g.lab[0], lab_a=g.lab[1], lab_b=g.lab[2],
            status="review" if g.flags else "keep", flags=";".join(g.flags), file=relative.as_posix()))
    write_csv(output / "objects.csv",
              ("source", "class", "class_id", "split", "frame", "index", "x", "y", "width", "height", "area",
               "solidity", "aspect", "r", "g", "b", "hue", "saturation", "lab_l", "lab_a",
               "lab_b", "status", "flags", "file"), records)
    write_csv(output / "frames.csv", ("source", "class", "class_id", "split", "frame",
              "duplicate_of", "x0", "x1", "objects"),
              (dict(row, class_id=class_ids[row["class"]], split=frame_splits.get(row["frame"], ""))
               for row in images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="каталог распакованных снимков КЛАСС_СНИМОК")
    parser.add_argument("output", type=Path, help="каталог для train, test, classes.txt и таблиц CSV")
    parser.add_argument("--band", type=int, nargs=2, metavar=("LEFT", "RIGHT"),
                        help="столбцы [LEFT, RIGHT), по умолчанию определяется бирюзовое поле")
    parser.add_argument("--min-area", type=int, default=60, help="минимальная площадь маски, px? (60)")
    parser.add_argument("--min-solidity", type=float, default=.82,
                        help="минимальное отношение площади маски к площади её выпуклой оболочки (0.82)")
    parser.add_argument("--outlier-iqr", type=float, default=3.0,
                        help="множитель межквартильного размаха для выбросов площади и цвета (3)")
    parser.add_argument("--test-fraction", type=float, default=.2,
                        help="доля кадров каждого класса для test (0.2). 0 отключает test")
    parser.add_argument("--holdout-pattern", help="шаблон пути исходного кадра для отдельной папки holdout")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if not source.is_dir():
        parser.error("source должен быть каталогом со снимками")
    if output == source or source in output.parents:
        parser.error("output должен лежать вне source")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("output должен быть новым или пустым каталогом")
    if args.min_area < 1 or not 0 < args.min_solidity <= 1 or not math.isfinite(args.outlier_iqr) or args.outlier_iqr <= 0:
        parser.error("проверьте --min-area, --min-solidity и --outlier-iqr")
    if not 0 <= args.test_fraction < 1:
        parser.error("--test-fraction должен лежать в диапазоне [0, 1)")

    cv2.setNumThreads(2)
    try:
        grains, images = read_sources(source, args.band, args.min_area, args.min_solidity)
        class_ids, frame_splits = split_frames(grains, images, args.test_fraction, args.holdout_pattern)
        flag_statistical_outliers(grains, args.outlier_iqr, frame_splits)
        counts = Counter((g.label, "review" if g.flags else frame_splits[g.frame]) for g in grains)
        required_splits = {"train"}
        if args.test_fraction:
            required_splits.add("test")
        if args.holdout_pattern:
            required_splits.add("holdout")
        for label in class_ids:
            for split in sorted(required_splits):
                if not counts[label, split]:
                    raise ValueError(f"класс {label}: после фильтрации не осталось зёрен для {split}")
        export(output, grains, images, class_ids, frame_splits)
    except (ValueError, OSError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")
    duplicates = sum(bool(row["duplicate_of"]) for row in images)
    print(f"Кадров {len(images)}, дублей {duplicates}, выделено контуров {len(grains)}")
    for label, class_id in class_ids.items():
        print(f"{class_id} {label} " + ", ".join(f"{split}={counts[label, split]}"
                                                for split in ("train", "test", "holdout", "review")
                                                if counts[label, split]))


if __name__ == "__main__":
    main()