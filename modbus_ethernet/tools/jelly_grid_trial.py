#!/usr/bin/env python3
"""Пробная коррекция сетки Jelly 4. Запуск на плате описан в --help."""

import argparse
from ctypes import create_string_buffer
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


DEFAULT_WINDOWS = [(448, 512), (1488, 1552)]


@dataclass
class RowPattern:
    channel: int
    clean: np.ndarray
    affected: np.ndarray
    damaged_column_parity: int


def reference_means(image, windows):
    """Средние яркости для пары чётных и нечётных столбцов в каждом окне."""
    return np.stack([
        image[:, left:right].reshape(len(image), -1, 2, 3).mean(axis=1)
        for left, right in windows
    ], axis=1)


def fit_rows(empty_frame, windows):
    references = reference_means(empty_frame, windows)
    patterns = []
    for row_parity in (0, 1):
        samples = references[row_parity::2]
        gaps = samples[:, :, 1] - samples[:, :, 0]
        low, high = np.percentile(gaps.mean(axis=1), [10, 90], axis=0)
        channel = int(np.argmax(high - low))
        midpoint = (high[channel] + low[channel]) / 2
        upper = gaps[:, :, channel].mean(axis=1) > midpoint
        if min(upper.sum(), (~upper).sum()) < 12:
            patterns.append(None)
            continue
        first = np.median(samples[~upper], axis=0)
        second = np.median(samples[upper], axis=0)
        first_gap = first[:, 1] - first[:, 0]
        second_gap = second[:, 1] - second[:, 0]
        if np.abs(first_gap[:, channel]).sum() > np.abs(second_gap[:, channel]).sum():
            first, second = second, first
            first_gap, second_gap = second_gap, first_gap
        clean_gap, affected_gap = first_gap[:, channel], second_gap[:, channel]
        displacement = affected_gap - clean_gap
        shift_by_parity = np.linalg.norm(second - first, axis=2)
        dominant = shift_by_parity.argmax(axis=1)
        if (
            (np.abs(displacement) < 6).any()
            or displacement[0] * displacement[1] <= 0
            or (np.abs(clean_gap) > 0.4 * np.abs(affected_gap)).any()
            or dominant[0] != dominant[1]
            or (shift_by_parity.max(axis=1) < 2 * shift_by_parity.min(axis=1)).any()
        ):
            patterns.append(None)
            continue
        patterns.append(RowPattern(channel, clean_gap, affected_gap, int(dominant[0])))
    return patterns


def affected_rows(image, windows, patterns):
    references = reference_means(image, windows)
    selected = []
    for row_parity, pattern in enumerate(patterns):
        if pattern is None:
            selected.append(np.array([], dtype=np.intp))
            continue
        samples = references[row_parity::2, :, :, pattern.channel]
        gaps = samples[:, :, 1] - samples[:, :, 0]
        amplitude = (gaps - pattern.clean) / (pattern.affected - pattern.clean)
        agree = ((amplitude >= 0.65) & (amplitude <= 1.4)).all(axis=1)
        selected.append(np.flatnonzero(agree) * 2 + row_parity)
    return selected


def restore(image, windows, patterns):
    corrected = image.copy()
    rows_to_restore = affected_rows(image, windows, patterns)
    for pattern, rows in zip(patterns, rows_to_restore):
        if not len(rows):
            continue
        column = pattern.damaged_column_parity
        source = image[rows, 1-column::2].astype(np.uint16)
        adjacent = (source[:, :-1] + source[:, 1:] + 1) // 2
        if column == 0:
            corrected[rows, 0] = source[:, 0]
            corrected[rows, 2::2] = adjacent
        else:
            corrected[rows, -1] = source[:, -1]
            corrected[rows, 1:-1:2] = adjacent
    return corrected, rows_to_restore


def validate_windows(width, windows):
    if width % 2 or any(
        left % 2 or right % 2 or not 0 <= left < right <= width or right-left < 32
        for left, right in windows
    ) or windows[0][1] > windows[1][0]:
        raise ValueError("Нужны два неперекрывающихся окна от 32 пикселей с чётными границами X")


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось открыть {path}")
    return image


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Не удалось записать {path}")


def report(stage, patterns, rows):
    details = [f"Этап подбора параметров — {stage}"]
    for y, (pattern, selected) in enumerate(zip(patterns, rows)):
        if pattern is None:
            details.append(f"Чётность Y {y}. Устойчивый рисунок не найден")
        else:
            channel = "BGR"[pattern.channel]
            details.append(f"Чётность Y {y}. Канал {channel}, затронутая чётность X "
                           f"{pattern.damaged_column_parity}, строк в тесте {len(selected)}")
            details.append(f"  Перепад в двух опорных окнах. Чистый "
                           f"{pattern.clean.round(1)}, с сеткой {pattern.affected.round(1)}")
    return details


def capture(lc, cam, rows, discard=0):
    shape = (cam.height, cam.width, cam.channels)
    if cam.height % 2 or cam.channels != 3:
        raise ValueError(f"Нужна цветная порция с чётной высотой. Получено {shape}")
    native = cam.native_capture
    buf = None if native else create_string_buffer(int(np.prod(shape)))
    count = (rows + cam.height - 1) // cam.height
    pieces = []
    errors = 0
    for i in range(count + discard + 16):
        if native:
            ret, piece = native.acquire(lc.IDX, shape)
        else:
            ret = cam.ksj.KSJ_CaptureRgbData(lc.IDX, buf)
            if ret == 0:
                piece = np.frombuffer(buf, np.uint8).reshape(shape).copy()
        if ret:
            errors += 1
            if errors > 16:
                raise RuntimeError(f"Не удалось снять серию, KSJ вернул код {ret}")
            continue
        if i - errors < discard:
            continue
        if lc.FLIP_PIECES:
            piece = np.ascontiguousarray(piece[::-1])
        pieces.append(piece)
        if len(pieces) == count:
            return np.concatenate(pieces)
    raise RuntimeError("Камера не вернула ожидаемое число строк")


def get_color_images(cam, sdk_image):
    return np.concatenate([
        cam.process(sdk_image[start:start+cam.height].copy())
        for start in range(0, len(sdk_image), cam.height)
    ])


def capture_trial(args, windows):
    from server import line_camera as lc

    cam = lc.LineCamera()
    cam.open()
    try:
        validate_windows(cam.width, windows)
        cam._load_flat()
        input("Оставьте фон пустым и нажмите Enter для калибровки… ")
        warmup = capture(lc, cam, 1024, discard=64)
        warmup_color = get_color_images(cam, warmup)
        raw_patterns = fit_rows(warmup, windows)
        color_patterns = fit_rows(warmup_color, windows)

        input(f"Нажмите Enter и подайте несколько зёрен. Запись {args.seconds:g} с… ")
        rows = int(np.ceil(args.seconds / cam.piece_sec)) * cam.height
        test = capture(lc, cam, rows, discard=4)
        before = get_color_images(cam, test)
        if all(pattern is not None for pattern in raw_patterns):
            restored, selected = restore(test, windows, raw_patterns)
            after = get_color_images(cam, restored)
            stage, patterns = "выход SDK, до WB и CCM", raw_patterns
        else:
            after, selected = restore(before, windows, color_patterns)
            stage, patterns = "после WB и CCM", color_patterns
    finally:
        cam.close()
    return test, before, after, report(stage, patterns, selected) + [
        f"Порция SDK {cam.width} × {cam.height}, выдержка {cam.exposure_ms:g} мс.",
        f"Окна X по сенсору {windows}."
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Подбор параметров на пустом фоне и проверка на зёрнах. "
        "Для живой съёмки файл положить рядом с run.sh и остановить сервер."
    )
    parser.add_argument("--offline", nargs=2, metavar=("WARMUP_PNG", "TEST_PNG"),
                        help="проверка по двум кадрам без открытия камеры")
    parser.add_argument("--seconds", type=float, default=1.5, help="время записи на камере, 0.1–3 с")
    parser.add_argument("--windows", nargs=4, type=int, default=[448, 512, 1488, 1552],
                        metavar=("L1", "R1", "L2", "R2"), help="границы двух свободных зон по X")
    parser.add_argument("--out", type=Path, help="новый каталог для результатов")
    args = parser.parse_args()
    if not 0.1 <= args.seconds <= 3:
        parser.error("--seconds должен быть в диапазоне 0.1–3")
    windows = [tuple(args.windows[:2]), tuple(args.windows[2:])]
    if args.offline:
        warmup, before = map(read_image, args.offline)
        validate_windows(warmup.shape[1], windows)
        if warmup.shape[1:] != before.shape[1:]:
            parser.error("Оба файла должны иметь одинаковую ширину")
        patterns = fit_rows(warmup, windows)
        after, selected = restore(before, windows, patterns)
        sdk = None
        log = report("сохранённый цветной кадр", patterns, selected)
    else:
        sdk, before, after, log = capture_trial(args, windows)
    directory = args.out or Path("runs/snapshots") / datetime.now().strftime("grid_trial_%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True, exist_ok=False)
    if sdk is not None:
        save_image(directory / "01_sdk.png", sdk)
    save_image(directory / "02_before.png", before)
    save_image(directory / "03_corrected.png", after)
    save_image(directory / "04_median3.png", cv2.medianBlur(before, 3))
    log.append(f"Результаты в {directory.resolve()}")
    (directory / "summary.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
