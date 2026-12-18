#!/usr/bin/env python3
"""Пробная настройка Jelly 4 по двум записям. Положить рядом с run.sh
и ранее использованным jelly_grid_trial.py. Рабочая папка и конфиг камеры
используются как при предыдущем тесте. Для съёмки сервер нужно остановить.
"""

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from jelly_grid_trial import (
    affected_rows, capture, fit_rows, get_color_images, read_image, save_image,
    validate_windows,
)


def select_strip(image, empty, x0, x1, height=512, piece_rows=8):
    """Extract full SDK pieces around the strongest departure from empty belt."""
    if len(image) <= height:
        return image, 0
    # Red foreground signal usually has the most contrast on blue. Use all
    # channels so the same selection works for the neutral test target.
    delta = image[:, x0:x1:4].astype(np.float32) - np.median(empty[:, x0:x1:4], axis=0)
    # A change confined to alternating pixels in the empty background should
    # contribute less than the object or the calibration target.
    activity = np.maximum(np.abs(delta).max(axis=2) - 35, 0).sum(axis=1)
    height = height // piece_rows * piece_rows
    score = np.convolve(activity, np.ones(height), mode="valid")
    start = int(np.argmax(score)) // piece_rows * piece_rows
    return image[start:start + height], start


def neighbors(image, rows, channel, parity):
    clean = image[rows, 1-parity::2, channel].astype(np.float32)
    # Every affected interior pixel is bracketed by two intact pixels.
    left = np.pad(clean, ((0, 0), (1, 0)), mode="edge")[:, :clean.shape[1]] if parity == 0 else clean
    right = clean if parity == 0 else np.pad(clean, ((0, 0), (0, 1)), mode="edge")[:, 1:]
    return left, right


def intensity_model(target, rows, x0, x1, pattern):
    """Fit clean level as a function of the affected level on flat areas."""
    if len(rows) < 8:
        return None
    channel, parity = pattern.channel, pattern.damaged_column_parity
    left, right = neighbors(target, rows, channel, parity)
    affected = target[rows, parity::2, channel]
    xs = np.arange(parity, target.shape[1], 2)
    guide = (left + right) * 0.5
    # Learn from level patches. Exclude outlines, shadows across an edge and
    # clipped samples. Background samples are useful as one of the levels.
    guide_slope = np.maximum(
        np.abs(guide - np.roll(guide, 1, axis=1)),
        np.abs(guide - np.roll(guide, -1, axis=1)),
    )
    good = (
        (xs >= x0) & (xs < x1) & (np.abs(left - right) <= 3) & (guide_slope <= 3)
        & (guide >= 3) & (guide <= 250) & (affected >= 3) & (affected <= 250)
    )
    levels = []
    for level in range(0, 256, 8):
        mask = good & (guide >= level) & (guide < level+8)
        if mask.sum() >= 60:
            levels.append((float(np.median(affected[mask])), float(np.median(guide[mask]))))
    if len(levels) < 4:
        return None
    source, dest = np.asarray(levels).T
    if np.ptp(source) < 28 or np.ptp(dest) < 28:
        return None
    slope, intercept = np.polyfit(source, dest, 1)
    error = np.max(np.abs(dest - (source*slope + intercept)))
    if not (0.6 <= slope <= 1.6 and error <= 5):
        return None
    return float(slope), float(intercept), float(source.min()), float(source.max())


def fix_grid(image, windows, patterns, models):
    result = image.copy()
    selected = affected_rows(image, windows, patterns)
    for pattern, rows, model in zip(patterns, selected, models):
        if not len(rows):
            continue
        channel, parity = pattern.channel, pattern.damaged_column_parity
        left, right = neighbors(image, rows, channel, parity)
        estimate = (left + right) * 0.5
        if model is not None:
            slope, intercept, minimum, maximum = model
            measured = image[rows, parity::2, channel].astype(np.float32)
            calibrated = measured * slope + intercept
            # Use a pointwise correction within the observed range. Fade to
            # green-only interpolation at clipping or outside that range.
            confidence = np.clip(np.minimum(measured-minimum+8, maximum-measured+8)/8, 0, 1)
            confidence[(measured <= 2) | (measured >= 253)] = 0
            estimate += confidence * (calibrated-estimate)
        result[rows, parity::2, channel] = np.clip(np.rint(estimate), 0, 255).astype(np.uint8)
    return result, selected


def gradients(image):
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 0.8)
    return np.stack([cv2.Sobel(smooth, cv2.CV_32F, 1, 0),
                     cv2.Sobel(smooth, cv2.CV_32F, 0, 1)], axis=2)


def fit_shift(anchor, channel, support, limit=4):
    """Return the (dx, dy) sample offset of a channel relative to G."""
    y, x = np.nonzero(support)
    if len(x) < 200:
        return None, "мало общих границ"
    stride = max(1, len(x)//12000)
    y, x = y[::stride], x[::stride]
    reference = anchor[y, x]
    eigenvalues = np.linalg.eigvalsh(reference.T @ reference)
    if eigenvalues[0] < 0.10 * eigenvalues[1]:
        return None, "нужны границы двух направлений"
    reference_norm = np.linalg.norm(reference)

    def score(other):
        # The signed slopes on a black-to-gray or gray-to-white edge must
        # have the same direction in every channel.
        norm = reference_norm * np.linalg.norm(other)
        return float(np.sum(reference*other)/norm) if norm else 0.0

    samples = np.array([[score(channel[y+dy, x+dx]) for dx in range(-limit, limit+1)]
                        for dy in range(-limit, limit+1)])
    by, bx = np.unravel_index(samples.argmax(), samples.shape)
    start, best = samples[limit, limit], samples[by, bx]
    if by in (0, 2*limit) or bx in (0, 2*limit):
        return None, "максимум на краю диапазона ±4 px"
    if best < 0.77:
        return None, f"слабое совпадение границ ({best:.3f})"
    # Fit a local 2D quadratic. Mixed derivatives matter on slanted edges.
    zz, xx = np.mgrid[-1:2, -1:2]
    mat = np.stack([xx*xx, zz*zz, xx*zz, xx, zz, np.ones_like(xx)], axis=-1)
    a, b, cross, gx, gy, _ = np.linalg.lstsq(
        mat.reshape(9, 6), samples[by-1:by+2, bx-1:bx+2].ravel(), rcond=None,
    )[0]
    hessian = np.array([[2*a, cross], [cross, 2*b]])
    frac = np.zeros(2)
    if np.linalg.eigvalsh(hessian).max() < -1e-5:
        estimate = np.linalg.solve(hessian, -np.array([gx, gy]))
        if np.max(np.abs(estimate)) <= 0.85:
            frac = estimate
    offset = np.array([bx-limit, by-limit], dtype=float) + frac
    return tuple(offset), f"совпадение границ {start:.3f} → {best:.3f}"


def shifts_from_target(target, x0, x1):
    roi = target[:, x0:x1]
    g = gradients(roi[:, :, 1])
    magnitude = np.linalg.norm(g, axis=2)
    # A calibration target should fill the center of the ROI while it
    # passes. Exclude the exterior outline if its gradient would leave the ROI.
    support = magnitude > max(13, float(np.percentile(magnitude, 98))*0.30)
    support[:6] = support[-6:] = False
    support[:, :8] = support[:, -8:] = False
    results = {}
    log = []
    for channel, label in [(2, "R"), (0, "B")]:
        offset, explanation = fit_shift(g, gradients(roi[:, :, channel]), support)
        results[label] = offset
        log.append(f"{label} относительно G  {offset if offset is None else tuple(round(v, 2) for v in offset)}. {explanation}")
    return results, log


def apply_shifts(image, shifts):
    result = image.copy()
    for channel, name in [(2, "R"), (0, "B")]:
        if shifts[name] is None:
            continue
        dx, dy = shifts[name]
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        result[:, :, channel] = cv2.warpAffine(
            image[:, :, channel], matrix, image.shape[1::-1],
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
        )
    return result


def evaluate(empty, target, test, windows, target_band):
    x0, x1 = target_band
    patterns = fit_rows(empty, windows)
    rows = affected_rows(target, windows, patterns)
    models = [intensity_model(target, selected, x0, x1, pattern) if pattern is not None else None
              for pattern, selected in zip(patterns, rows)]
    neutral, _ = fix_grid(target, windows, patterns, models)
    fixed, found = fix_grid(test, windows, patterns, models)
    shifts, log = shifts_from_target(neutral, x0, x1)
    aligned = apply_shifts(fixed, shifts)
    for row_parity, (pattern, model, selected) in enumerate(zip(patterns, models, found)):
        if pattern is None:
            log.append(f"Y {row_parity}. Стабильная сетка на выходе SDK не распознана")
        else:
            method = "поправка яркости по мишени и интерполяция вне охваченных уровней" if model else "интерполяция одного канала"
            log.append(f"Y {row_parity}, X {pattern.damaged_column_parity}, канал {'BGR'[pattern.channel]}. "
                       f"{method}. Обработано {len(selected)} строк из {len(test)//2}")
            if model is not None:
                log.append(f"  коэффициент, смещение, входной диапазон  {np.round(model, 2).tolist()}")
    return fixed, aligned, neutral, apply_shifts(neutral, shifts), log


def run_camera(args, windows, target_band):
    from server import line_camera as lc

    cam = lc.LineCamera()
    cam.open()
    try:
        validate_windows(cam.width, windows)
        cam._load_flat()
        x0, x1 = target_band
        if not 0 <= x0 < x1 <= cam.width or x1-x0 < 64:
            raise ValueError("Полоса мишени должна быть внутри сенсора и шире 64 px")
        input("Оставьте фон пустым и нажмите Enter… ")
        empty = capture(lc, cam, 1024, discard=64)
        rows = int(np.ceil(args.seconds / cam.piece_sec)) * cam.height
        input(f"Нажмите Enter и пропустите серую мишень через центр. Запись {args.seconds:g} с… ")
        target, y_target = select_strip(capture(lc, cam, rows, discard=4), empty, x0, x1, 768, cam.height)
        input(f"Нажмите Enter и пропустите зёрна через центр. Запись {args.seconds:g} с… ")
        test, y_test = select_strip(capture(lc, cam, rows, discard=4), empty, x0, x1, 512, cam.height)
        fixed, aligned, neutral, neutral_aligned, log = evaluate(empty, target, test, windows, target_band)
        images = {
            "00_empty_sdk": empty, "01_target_sdk": target, "02_grains_sdk": test,
            "03_grains_before": get_color_images(cam, test),
            "04_grains_grid_only": get_color_images(cam, fixed),
            "05_grains_aligned": get_color_images(cam, aligned),
            "06_target_grid_only": neutral, "07_target_aligned": neutral_aligned,
        }
        log += [f"Порция {cam.width} × {cam.height}. Первые строки вырезок мишени и зёрен {y_target} и {y_test}.",
                "Все PNG сохраняются в ширине сенсора. Выравнивание применяется до WB и CCM."]
        return images, log
    finally:
        cam.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=float, default=1.5, help="длительность каждой записи, 0.3–3 с")
    p.add_argument("--windows", nargs=4, type=int, default=[448, 512, 1488, 1552])
    p.add_argument("--band", nargs=2, type=int, default=[576, 1472],
                   help="зона мишени, границы по X")
    p.add_argument("--out", type=Path)
    p.add_argument("--offline-sdk", nargs=3, metavar=("EMPTY", "TARGET", "GRAINS"),
                   help="три полноразмерных PNG SDK из прошлой записи")
    args = p.parse_args()
    if not 0.3 <= args.seconds <= 3:
        p.error("--seconds должен быть в диапазоне 0.3–3")
    windows = [tuple(args.windows[:2]), tuple(args.windows[2:])]
    x0, x1 = args.band
    if args.offline_sdk:
        empty, target, test = map(read_image, args.offline_sdk)
        if empty.shape[1:] != target.shape[1:] or empty.shape[1:] != test.shape[1:]:
            p.error("Ожидаются три кадра SDK одинаковой ширины")
        validate_windows(test.shape[1], windows)
        if not 0 <= x0 < x1 <= test.shape[1] or x1-x0 < 64:
            p.error("Полоса мишени должна быть внутри сенсора и шире 64 px")
        fixed, aligned, neutral, neutral_aligned, log = evaluate(empty, target, test, windows, args.band)
        images = {"04_grains_grid_only": fixed, "05_grains_aligned": aligned,
                  "06_target_grid_only": neutral, "07_target_aligned": neutral_aligned}
        log.append("Режим обработки сохранённых PNG SDK. Цветовые настройки сервера не применены.")
    else:
        images, log = run_camera(args, windows, args.band)
    out = args.out or Path("runs/snapshots") / datetime.now().strftime("color_trial_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    for name, image in images.items():
        save_image(out / (name+".png"), image)
    log.append(f"Результаты в {out.resolve()}")
    (out/"summary.txt").write_text("\n".join(log)+"\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
