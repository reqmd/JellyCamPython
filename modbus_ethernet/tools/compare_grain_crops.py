"""Compare the dataset extractor and the production STREAM detector on saved BGR frames."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from ml.filter_grain_objects import IMAGE_EXTENSIONS, extract_grains
from ..server import line_camera as camera
from ..server.stream_detector import make_stream_detector


def read_frame(path):
    frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[1] != camera.SENSOR_WIDTH:
        raise ValueError(f'{path}: ожидается цветной кадр шириной {camera.SENSOR_WIDTH}')
    return frame


def sorting_crops(frame, background, piece_rows, rows_per_sec):
    settings = dict(vars(camera), ROWS_PER_SEC=rows_per_sec, MASK_CAPTURE_BLOCKS=0)
    detector = make_stream_detector(camera.ObjectDetector, settings)(background, piece_rows)
    detector.frames_enabled = False
    crops = []

    def collect(lo, hi):
        objects, _ = detector.extract_objects(lo, hi)
        crops.extend(obj for obj in objects if obj['row1'] <= len(frame))

    detector.on_run = collect
    # Finish tracks still active at the end of the frame. Each frame is replayed independently.
    extra_rows = (-len(frame)) % piece_rows + piece_rows + int(settings['GAP_ROWS'])
    rows = np.concatenate((frame, np.broadcast_to(background, (extra_rows, *background.shape))))
    for start in range(0, len(rows), piece_rows):
        detector.feed(rows[start:start + piece_rows], (start + piece_rows) / rows_per_sec)
    if detector._cut_cpp_errors:
        raise RuntimeError('Ошибка вырезания C++ при воспроизведении')
    return crops


def bounds_iou(a, b):
    ax1, ay1 = a.x + a.width, a.y + a.height
    bx0, bx1, by0, by1 = (b[k] for k in ('x0', 'x1', 'row0', 'row1'))
    intersection = (max(0, min(ax1, bx1) - max(a.x, bx0)) *
                    max(0, min(ay1, by1) - max(a.y, by0)))
    return intersection / (a.width * a.height + (bx1 - bx0) * (by1 - by0) - intersection)


def pair_crops(offline, online, minimum_iou):
    candidates = {i: [] for i in range(len(offline))}
    reverse = {j: [] for j in range(len(online))}
    for i, grain in enumerate(offline):
        for j, obj in enumerate(online):
            iou = bounds_iou(grain, obj)
            if iou >= minimum_iou:
                candidates[i].append((j, iou))
                reverse[j].append(i)
    for i, matches in candidates.items():
        if len(matches) == 1:
            j, iou = matches[0]
            if len(reverse[j]) == 1:
                yield i, j, iou


def crop_stats(crop):
    pixels = crop[crop.any(axis=2)]
    if not len(pixels):
        return 0, 0.0
    b, g, r = pixels.astype(np.int16).T
    return len(pixels), 100 * float(np.mean((b - r > 30) & (b > g)))


def save_pair(path, offline, online):
    # Common pixel scale so the actual difference in crop size remains visible.
    height = max(offline.shape[0], online.shape[0]) + 4
    width = max(offline.shape[1], online.shape[1]) + 4
    pair = np.zeros((height, width * 2 + 1, 3), np.uint8)
    pair[:, width] = 80
    for offset, crop in ((0, offline), (width + 1, online)):
        h, w = crop.shape[:2]
        x, y = offset + (width - w) // 2, (height - h) // 2
        pair[y:y+h, x:x+w] = crop
    enlarged = cv2.resize(pair, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    cv2.imencode('.png', enlarged)[1].tofile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path, help='Каталог полноширинных кадров одного или нескольких классов')
    parser.add_argument('output', type=Path, help='Новый каталог отчёта')
    parser.add_argument('--background', type=Path, help='Снятый при сортировке background.npy, uint8 (2048, 3)')
    parser.add_argument('--piece-rows', type=int, default=int(camera.LINES * camera.SENSOR_ROWS))
    parser.add_argument('--rows-per-sec', type=float, default=float(camera.ROWS_PER_SEC))
    parser.add_argument('--min-iou', type=float, default=0.3)
    parser.add_argument('--images', type=int, default=40, help='Число сохраняемых пар для каждого класса')
    args = parser.parse_args()
    if args.piece_rows < 1 or not np.isfinite(args.rows_per_sec) or args.rows_per_sec <= 0:
        parser.error('частота и размер порции должны быть положительными')
    if not 0 < args.min_iou <= 1 or args.images < 0:
        parser.error('ожидается 0 < --min-iou <= 1 и --images >= 0')
    background = None if args.background is None else np.load(args.background, allow_pickle=False)
    if background is not None and (background.dtype != np.uint8 or
                                   background.shape != (camera.SENSOR_WIDTH, 3)):
        parser.error('background.npy должен содержать uint8 (2048, 3)')
    frames = sorted(p for p in args.frames.iterdir() if p.is_file()
                    and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not frames:
        parser.error('в каталоге нет изображений')
    args.output.mkdir(parents=True)
    cv2.setNumThreads(1)
    seen = set()
    frame_report, pair_report = [], []
    images_by_class = {}
    for path in frames:
        frame = read_frame(path)
        digest = hashlib.sha256(frame).digest()
        if digest in seen:
            continue
        seen.add(digest)
        label = path.stem.split('_')[0]
        offline, _ = extract_grains(frame, path.name, label, len(frame_report) + 1, None, 60, .82)
        offline = [g for g in offline if not g.flags]
        bg = np.median(frame, axis=0).astype(np.uint8) if background is None else background
        online = sorting_crops(frame, bg, args.piece_rows, args.rows_per_sec)
        pairs = list(pair_crops(offline, online, args.min_iou))
        frame_report.append(dict(frame=path.name, label=label, offline=len(offline),
                                 sorting=len(online), matched=len(pairs)))
        for i, j, iou in pairs:
            grain, obj = offline[i], online[j]
            crop = obj['crop']
            p0, blue0 = crop_stats(grain.crop)
            p1, blue1 = crop_stats(crop)
            image_name = ''
            count = images_by_class.get(label, 0)
            if count < args.images:
                image_name = f'{label}_{count+1:03d}.png'
                save_pair(args.output / image_name, grain.crop, crop)
                images_by_class[label] = count + 1
            pair_report.append(dict(frame=path.name, label=label, iou=round(iou, 4),
                                    x_offline=grain.x, y_offline=grain.y,
                                    x_sort=obj['x0'], y_sort=obj['row0'],
                                    width_offline=grain.width, height_offline=grain.height,
                                    width_sort=crop.shape[1], height_sort=crop.shape[0],
                                    pixels_offline=p0, pixels_sort=p1,
                                    blue_pct_offline=round(blue0, 2), blue_pct_sort=round(blue1, 2),
                                    image=image_name))
    for name, records in (('frames', frame_report), ('pairs', pair_report)):
        if records:
            with (args.output / f'{name}.csv').open('w', newline='', encoding='utf-8-sig') as fp:
                writer = csv.DictWriter(fp, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
    print(f'Кадры: {len(frame_report)}, пары: {len(pair_report)}. Отчёт: {args.output}')


if __name__ == '__main__':
    main()
