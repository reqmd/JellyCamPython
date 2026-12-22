"""Снять один проход или сравнить режимы на сохранённых строках SDK."""
import argparse
from ctypes import create_string_buffer
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np

from server import line_camera as lc
from server.paths import SNAPSHOT_DIR
from server.sensor_correction import SensorCorrection, WINDOWS, check_windows, OUTPUT_MODE, OUTPUT_SHIFTS
from .camera_tools import _grab


# Subpixel edge matching from jelly_color_trial.py. Use a moving neutral target.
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
        log.append(f"{label} относительно G  {offset if offset is None else tuple(round(float(v), 2) for v in offset)}. {explanation}")
    return results, log


def metrics(frame, windows):
    # Measure each window independently so opposite signs cannot cancel.
    x, y, b, red = [], [], [], []
    for l, r in windows:
        g = frame[:, l:r, 1]
        x.append(np.abs(g[:, 1::2].mean(1) - g[:, ::2].mean(1)))
        levels = g.mean(1)
        y.append(np.abs(levels[::2] - levels[1::2]))
        for channel, dest in [(0, b), (2, red)]:
            values = frame[:, l:r, channel].mean(1)
            dest.append(np.abs(values[::2] - values[1::2]))
    return {key: round(float(np.mean(values)), 3) for key, values in
            (("G_x", x), ("G_y", y), ("R_y", red), ("B_y", b))}


def save(folder, name, frame):
    if not cv2.imwrite(str(folder / (name + ".png")), frame):
        raise OSError(f"Не удалось записать {name}")


def measure_gap(empty, windows):
    """Estimate G odd-minus-even when a grid alternates with intact pairs."""
    if empty is None or empty.ndim != 3 or empty.shape[1:] != (lc.SENSOR_WIDTH, 3) or len(empty) < 64:
        raise ValueError("Для --empty нужен пустой фон SDK от 64 строк")
    estimates = []
    for l, r in windows:
        g = empty[:, l:r, 1]
        gaps = g[:, 1::2].mean(1) - g[:, ::2].mean(1)
        for y in (0, 1):
            low, high = np.percentile(gaps[y::2], [10, 90])
            if low > -6 or abs(high) > .4 * abs(low):
                raise ValueError("Нет устойчивых чистых строк и сетки G на пустом фоне")
            values = gaps[y::2]
            estimates.append(np.median(values[values < (low+high)/2]))
    if np.ptp(estimates) > 5:
        raise ValueError("Окна и чётности расходятся по амплитуде сетки")
    return round(float(np.median(estimates)), 2)


def replay_height(path, lines, rows):
    """Do not silently use today's LINES for a recording from another session."""
    if lines is not None:
        height = 2 * lines
    else:
        report = path.with_name("report.json")
        height = None
        if path.name == "00_sdk.png" and report.is_file():
            data = json.loads(report.read_text(encoding="utf-8"))
            if data.get("rows") == rows:
                height = data.get("piece_height")
        if height is None:
            return None
    if type(height) is not int or height < 2 or height % 2 or rows % height:
        raise ValueError("Нужны целые порции от начала записи. Проверьте --lines")
    return height


def compare(cam, frame, folder, band, empty=None, shifts_from=None, *, phase=True, max_offset=None):
    cfg = lc._flat_settings()
    settings = dict(cfg.get("sensor_correction", {}))
    if max_offset is not None:
        settings["max_offset"] = max_offset
    windows = check_windows(settings.get("windows", WINDOWS), cam.width)
    if empty and (not phase or cam.height > 2):
        settings["grid_gap"] = measure_gap(cv2.imread(str(empty)), windows)
        print("grid_gap только для этой пробы", settings["grid_gap"])
    report = dict(camera=cfg, grid_gap=settings.get("grid_gap", -24), exposure_ms=getattr(cam, "exposure_ms", None),
                  rate=getattr(cam, "capture_rate", None), windows=windows,
                  rows=len(frame), width=cam.width, modes={},
                  piece_height=cam.height if phase else None,
                  lines=cam.height//2 if phase else None)
    save(folder, "00_sdk", frame)
    # Keep the same WB, CCM, dark/flat settings for every variant.
    modes = ["off", "grid", "rows", "grid_rows"]
    if phase:
        modes.extend(["phase", "phase_rows"])
    if band:
        l, r = band
        if not 0 <= l < r <= cam.width or r-l < 64 or len(frame) < 16:
            raise ValueError("Для мишени нужна область не меньше 64×16")
        if any(l < b and r > a for a, b in windows):
            raise ValueError("Полоса мишени пересекает опорные окна")
        # Bound temporary Sobel arrays on the board. Select the strongest
        # horizontal variation inside the target band, starting on a pair.
        score = np.std(frame[:, l:r:4, 1], axis=1)
        span = min(768, len(frame))
        start = int(np.argmax(np.convolve(score, np.ones(span), mode="valid"))) // 2 * 2
        report["target_rows"] = [start, start+span]
        if phase:
            lo = start // cam.height * cam.height
            hi = ((start + span + cam.height - 1) // cam.height) * cam.height
            sensor = SensorCorrection(dict(settings, mode="phase_rows"), cam.width, cam.height)
            neutral = sensor.apply(frame[lo:hi])[start-lo:start-lo+span]
        else:
            neutral = SensorCorrection(dict(settings, mode="grid_rows"), cam.width).apply(
                frame[start:start+span])
        report["target_mode"] = "phase_rows" if phase else "grid_rows"
        shifts, details = shifts_from_target(neutral, l, r)
        print(*details, sep="\n")
        report.update(band=band, fit=details)
        settings["shifts"] = {k: [round(float(t), 4) for t in v] if v is not None else None
                              for k, v in shifts.items()}
    if shifts_from:
        source = json.loads(shifts_from.read_text(encoding="utf-8"))
        settings["shifts"] = source["shifts"]
        if not settings["shifts"] or any(settings["shifts"].get(k) is None for k in ("R", "B")):
            raise ValueError("В выбранном отчёте нет двух пригодных сдвигов")
    report["shifts"] = settings.get("shifts")
    if all((settings.get("shifts") or {}).get(k) is not None for k in ("R", "B")):
        modes.extend(["rgb", "grid_rgb", "grid_rows_rgb"])
        if phase:
            modes.append("phase_rows_rgb")
    else:
        print("Совмещение RGB пропущено. Нужны две надёжные оценки по мишени.")
    for name in modes:
        sensor = SensorCorrection(dict(settings, mode=name), cam.width, cam.height)
        corrected = sensor.apply(frame)
        if name != "off":
            save(folder, name + "_sdk", corrected)
        color = np.concatenate([cam.process_color(corrected[i:i+256])
                                for i in range(0, len(frame), 256)])
        save(folder, name + "_color", color)
        if name == "phase_rows":
            # Compare identical sensor rows, including all internal block boundaries.
            aligner = SensorCorrection(dict(settings, mode=OUTPUT_MODE), cam.width, cam.height)
            synced = aligner.align_output(color)
            save(folder, OUTPUT_MODE + "_color", synced)
            report["modes"][OUTPUT_MODE] = dict(
                color=metrics(synced, windows), delay_rows=aligner.delay,
                output_shifts=settings.get("output_shifts", OUTPUT_SHIFTS))
            del synced
        stats = dict(sdk=metrics(corrected, windows), color=metrics(color, windows),
                     grid_rows_fixed=sensor.fixed, pairs_adjusted=sensor.adjusted,
                     pairs_skipped=sensor.rejected)
        if sensor.rows:
            stats.update(max_offset=sensor.limit, row_channels=sensor.row_channels)
        report["modes"][name] = stats
        print(name, stats)
        if sensor.rows and sensor.rejected > .05 * len(frame):
            print("Внимание! Пропущено более 10% пар. Проверьте свободные окна и max_offset.")
    (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                        encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="полноразмерный BGR-кадр SDK до поправок")
    p.add_argument("--lines", type=int, help="для --input укажите LINES при записи (половина высоты порции)")
    p.add_argument("--empty", type=Path, help="измерить grid_gap по пустому кадру SDK только для этой пробы")
    p.add_argument("--max-offset", type=int, metavar="N", help="поправка 0–64 для этого сравнения, без записи в конфиг")
    p.add_argument("--seconds", type=float, default=1., help="длительность 0.1–3 с")
    alignment = p.add_mutually_exclusive_group()
    alignment.add_argument("--shifts-from", type=Path, help="прочитать только сдвиги из report.json мишени")
    alignment.add_argument("--target", type=int, nargs=2, metavar=("LEFT", "STOP"),
                   help="оценить сдвиги по движущейся серой мишени, например 576 1472")
    p.add_argument("--out", type=Path, help="новый каталог")
    a = p.parse_args()
    if not .1 <= a.seconds <= 3:
        p.error("--seconds от 0.1 до 3")
    if a.max_offset is not None and not 0 <= a.max_offset <= 64:
        p.error("--max-offset от 0 до 64")
    if a.lines is not None and not a.input:
        p.error("--lines применяется только к --input. При съёмке высоту сообщает SDK")
    phase = True
    cam = lc.LineCamera()
    folder = a.out or SNAPSHOT_DIR / datetime.now().strftime("correction_%Y%m%d_%H%M%S_%f")
    try:
        if a.input:
            if a.input.suffix.lower() != ".png":
                print("Для калибровки используйте исходный PNG без перекодирования.")
            frame = cv2.imread(str(a.input), cv2.IMREAD_UNCHANGED)
            if (frame is None or frame.dtype != np.uint8 or frame.ndim != 3
                    or frame.shape[1:] != (lc.SENSOR_WIDTH, 3) or len(frame) % 2):
                p.error("Нужны пары хронологических строк SDK 2048×3 uint8")
            if lc._flat_settings().get("ccm") == "sdk":
                p.error("Офлайн нужна численная CCM или null")
            try:
                height = replay_height(a.input, a.lines, len(frame))
            except ValueError as exc:
                p.error(str(exc))
            phase = height is not None
            if not phase:
                print("Неизвестна высота порции. Для сравнения phase укажите исходное число считываний через --lines.")
            cam.height, cam.width, cam.channels = height or lc.LINES*2, lc.SENSOR_WIDTH, 3
        else:
            cam.open()
            if cam.channels != 3 or cam.height % 2:
                p.error("Нужны пары строк BGR24")
        cam._load_flat()
        if not a.input:
            buf = create_string_buffer(cam.height*cam.width*cam.channels)
            input(f"Оставьте опорные окна свободными. Enter и сразу подайте "
                  f"{'мишень' if a.target else 'зёрна'}. Запись {a.seconds:g} с… ")
            frame = _grab(cam.ksj, buf, cam, int(np.ceil(a.seconds/cam.piece_sec)), strict=True)
    finally:
        if not a.input:
            cam.close()
    folder.mkdir(parents=True, exist_ok=False)
    print(folder.resolve())
    compare(cam, frame, folder, a.target, a.empty, a.shifts_from,
            phase=phase, max_offset=a.max_offset)


if __name__ == "__main__":
    main()
