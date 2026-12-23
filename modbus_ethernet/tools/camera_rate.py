"""Сравнение частоты выдачи BGR-порций KSJ SDK при фиксированной выдержке."""

import argparse
import math
from collections import Counter
from ctypes import byref, c_float, create_string_buffer
from statistics import quantiles
from time import perf_counter_ns


def read_setting(getter, index):
    value = c_float()
    rc = getter(index, byref(value))
    return value.value if rc == 0 else f"код SDK {rc}"


def report_settings(sdk, index, label):
    rate = read_setting(sdk.KSJ_GetFixedFrameRateEx, index)
    exposure = read_setting(sdk.KSJ_ExposureTimeGet, index)
    read_rate = f"{rate:.1f}" if isinstance(rate, float) else rate
    read_exposure = f"{exposure * 1000:.1f} мкс" if isinstance(exposure, float) else exposure
    print(f"  {label}: FIXED_RATE={read_rate}, выдержка={read_exposure}")


def configure(sdk, lc, rate, scans_per_piece, exposure_us):
    index = lc.IDX
    settings = (
        ("TriggerMode", sdk.KSJ_TriggerModeSet, (index, lc.TRIGGER_MODE)),
        ("FixedFrameRate", sdk.KSJ_SetFixedFrameRateEx, (index, rate)),
        ("ExposureTime", sdk.KSJ_ExposureTimeSet, (index, exposure_us / 1000)),
    )
    for name, setter, args in settings:
        rc = setter(*args)
        print(f"  Set {name}: {rc}")
        if rc != 0:
            raise lc.CameraError(f"{name}: установка не подтверждена, код SDK {rc}")

    rc = sdk.KSJ_CaptureSetFieldOfViewEx(index, 0, 0, lc.SENSOR_WIDTH,
                                        lc.SENSOR_ROWS, 0, 0, scans_per_piece)
    print(f"  Set CaptureFieldOfView: {rc}")
    if rc != 0:
        print(f"  замер пропущен: SDK отклонил размер порции (код {rc})")
        return None

    try:
        shape = lc._capture_format(sdk, scans_per_piece)
    except lc.CameraError as exc:
        print(f"  замер пропущен: {exc}")
        return None
    if shape[2] != 24:
        print(f"  замер пропущен: SDK вернул {shape[2]} бит на пиксель, ожидалось 24")
        return None
    return shape


def measure(capture, index, buffer, seconds):
    warmup_end = perf_counter_ns() + 500_000_000
    warmup_codes = Counter()
    while perf_counter_ns() < warmup_end:
        warmup_codes[capture(index, buffer)] += 1
    warmup_codes.pop(0, None)
    if warmup_codes:
        print(f"  коды SDK на прогреве, кроме 0: {dict(warmup_codes)}")

    codes = Counter()
    stamps = []
    start = end = perf_counter_ns()
    deadline = start + int(seconds * 1_000_000_000)
    while end < deadline:
        rc = capture(index, buffer)
        end = perf_counter_ns()
        codes[rc] += 1
        if rc == 0:
            stamps.append(end)

    elapsed = (end - start) / 1_000_000_000
    intervals = [(b - a) / 1_000_000 for a, b in zip(stamps, stamps[1:])]
    return elapsed, codes, intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exposure-us", type=float, default=100, help="выдержка в мкс (по умолчанию 100)")
    parser.add_argument("--seconds", type=float, default=12, help="длительность каждого замера (по умолчанию 12 с)")
    parser.add_argument("--rate", type=int, help="одна заданная частота считываний в секунду")
    parser.add_argument("--lines", nargs="+", type=int, default=[2, 8, 2], metavar="N",
                        help="размеры порций в считываниях при выбранной частоте (по умолчанию 2 8 2)")
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.exposure_us, args.seconds)):
        parser.error("выдержка и длительность должны быть конечными положительными числами")
    if args.rate is not None and not 1 <= args.rate <= 100000:
        parser.error("частота вне диапазона 1..100000")
    if args.seconds < 1:
        parser.error("длительность каждого замера должна быть от 1 секунды")
    if not all(1 <= lines <= 65535 for lines in args.lines):
        parser.error("размер порции должен быть от 1 до 65535 считываний")

    from server import line_camera as lc

    cam = lc.LineCamera()
    try:
        sdk = cam._load()
        cam._initialize_sdk(sdk)
        lc._check_sdk("KSJ_CaptureSetTimeOut", sdk.KSJ_CaptureSetTimeOut(lc.IDX, 1000))
        print("Замер выдачи KSJ_CaptureRgbData в заранее выделенный буфер. Успешный захват: код 0.")
        cases = ([(args.rate, lines) for lines in args.lines] if args.rate is not None
                 else [(2000, 2)] + [(4000, lines) for lines in args.lines])
        measured = 0
        for number, (rate, scans_per_piece) in enumerate(cases, 1):
            print(f"\n[{number}/{len(cases)}] задано {rate} считываний/с, LINES={scans_per_piece}, "
                  f"выдержка {args.exposure_us:g} мкс", flush=True)
            shape = configure(sdk, lc, rate, scans_per_piece, args.exposure_us)
            if shape is None:
                continue
            width, height, bits = shape
            expected_ms = scans_per_piece / rate * 1000
            print(f"  порция {width}×{height}, BGR{bits}, расчётный интервал {expected_ms:.3f} мс")
            report_settings(sdk, lc.IDX, "до замера")
            buffer = create_string_buffer(width * height * (bits // 8))
            def capture(index, destination):
                rc = sdk.KSJ_CaptureRgbData(index, destination)
                if rc != 0 and rc not in lc.DISCARD_FRAME_CODES:
                    if lc._capture_format(sdk, scans_per_piece) != shape:
                        raise lc.CameraError(f"после ошибки SDK {rc} изменился формат порции")
                return rc

            elapsed, codes, intervals = measure(capture, lc.IDX, buffer, args.seconds)
            pieces_per_sec = codes[0] / elapsed
            scans_per_sec = pieces_per_sec * scans_per_piece
            print(f"  за {elapsed:.3f} с коды захвата SDK: {dict(sorted(codes.items()))}")
            print(f"  получено {pieces_per_sec:.1f} порций/с, {scans_per_sec:.1f} считываний/с, "
                  f"{pieces_per_sec * height:.1f} строк/с ({scans_per_sec / rate:.1%} от цели)")
            if len(intervals) >= 2:
                p = quantiles(intervals, n=100, method="inclusive")
                print(f"  между успешными порциями, мс: P50={p[49]:.3f}, P95={p[94]:.3f}, "
                      f"P99={p[98]:.3f}, максимум={max(intervals):.3f}")
                late = sum(dt > expected_ms * 1.5 for dt in intervals)
                print(f"  интервалов больше {expected_ms * 1.5:.3f} мс: {late}")
            else:
                print("  мало успешных порций для расчёта интервалов")
            report_settings(sdk, lc.IDX, "после замера")
            measured += 1
        if measured == 0:
            raise lc.CameraError("SDK не принял ни один размер порции")
    except lc.CameraError as exc:
        raise SystemExit(f"Проверка остановлена: {exc}") from exc
    finally:
        cam.close()


if __name__ == "__main__":
    main()
