"""Проверка соответствия координаты камеры и светодиода клапана."""

import argparse
import math
import queue
import threading
import time
from contextlib import ExitStack

import numpy as np

from server import line_camera
from server import sorter
from server import valve_config
from server import valves


BACKGROUND_BLOCKS = 64
MIN_OBJECT_WIDTH = 6
STABLE_SECONDS = 0.075
FLASH_INTERVAL = 0.15


class ValveFlashes:
    """Одна серия импульсов на устойчивое появление или смену клапана."""

    def __init__(self, count):
        self.count = count
        self.candidate = None
        self.changed_at = 0.0
        self.active = None
        self.remaining = 0
        self.next_flash = 0.0

    def update(self, target, now):
        if target != self.candidate:
            self.candidate = target
            self.changed_at = now

        if target != self.active and now - self.changed_at >= STABLE_SECONDS:
            self.active = target
            self.remaining = self.count if target is not None else 0
            self.next_flash = now

        if target != self.active or self.remaining == 0 or now < self.next_flash:
            return None

        self.remaining -= 1
        self.next_flash = now + FLASH_INTERVAL
        return self.count - self.remaining


def object_x(band, background, threshold):
    """Центр самой широкой области отличия в координатах полосы."""
    # У двух рядов сенсора разные уровни фона. Сравниваем каждый со своим.
    rows = band.astype(np.int16).reshape(-1, *background.shape)
    changed = (np.abs(rows - background).max(axis=-1) > threshold)
    columns = changed.reshape(-1, band.shape[1]).sum(axis=0) * 2 >= band.shape[0]
    n = np.count_nonzero(columns)
    if n < MIN_OBJECT_WIDTH or n > band.shape[1] // 3:
        return None

    edges = np.flatnonzero(np.diff(columns.astype(np.int8), prepend=0, append=0))
    starts, ends = edges[::2], edges[1::2]
    sizes = ends - starts
    best = sizes.argmax()
    if sizes[best] < MIN_OBJECT_WIDTH:
        return None
    return (starts[best] + ends[best] - 1) / 2


def valve_layout(width):
    if not sorter.CFG.get("valve_x") and not valve_config.load_valves():
        raise ValueError("Сначала сохраните координаты клапанов в приложении "
                         f"или задайте sorting.valve_x. Ожидался {valve_config.VALVE_FILE}")
    zones = [(lo, hi, i + 1, sorter.board_valve(i))
             for lo, hi, i in sorter.valve_zones()]
    axis = sorter._mirror_axis()
    if (not zones or any(not (lo < hi and lo < width and hi > 0 and valve is not None)
                         for lo, hi, _, valve in zones)
            or (axis is not None and not math.isfinite(axis))):
        raise ValueError("Проверьте координаты, зеркальность и число клапанов")
    return zones, axis


def read_band(camera, x0, x1):
    try:
        _, piece, *_ = camera.frames.get(timeout=2.0)
    except queue.Empty as exc:
        raise line_camera.CameraError(
            f"камера перестала отдавать строки: {camera.status()}") from exc
    return piece[:, x0:x1]


def run(args, units, unit_ms):
    with ExitStack() as cleanup:
        camera = line_camera.LineCamera()
        cleanup.callback(camera.close)
        camera.open()
        camera._load_flat()
        x0, x1 = line_camera.X0, line_camera.X1
        if not (camera.channels == 3 and camera.chunk_rows % 2 == 0
                and 0 <= x0 < x1 <= camera.width):
            raise ValueError("Ожидались цветная камера, чётное число строк и корректная полоса")
        zones, axis = valve_layout(camera.width)

        print("До сообщения «Готово» держите поле камеры пустым.", flush=True)
        grabber = threading.Thread(target=camera._grabber, name="захват", daemon=True)
        camera._running = True
        grabber.start()
        camera._threads.append(grabber)

        sample = np.concatenate([read_band(camera, x0, x1) for _ in range(BACKGROUND_BLOCKS)])
        background = np.rint(np.median(sample.reshape(-1, 2, x1 - x0, 3),
                                       axis=0)).astype(np.int16)
        board = None if args.dry_run else cleanup.enter_context(valves.ValveBoard())
        flashes = ValveFlashes(args.flashes)
        mirror = "выкл." if axis is None else f"вокруг x={axis:g}"
        print(f"Готово. ROI={x0}:{x1}, порог={args.threshold}, зеркальность {mirror}, "
              f"{args.flashes} импульса по {units * unit_ms:g} мс "
              f"({units} ед. SPI). Ctrl+C для выхода.", flush=True)
        if args.dry_run:
            print("Пробный режим. Вывод в консоль без отправки по SPI.", flush=True)

        while True:
            band = read_band(camera, x0, x1)
            x = object_x(band, background, args.threshold)
            target = None
            if x is not None:
                x += x0
                mapped = x if axis is None else 2 * axis - x
                target = next(((app, valve) for lo, hi, app, valve in zones
                               if lo <= mapped < hi), None)

            flash = flashes.update(target, time.monotonic())
            if flash is None:
                continue

            app, valve = target
            if board is not None:
                board.open_valves([valve], units)
            stamp = time.strftime("%H:%M:%S")
            print(f"{stamp} x={x:.1f} → x клапана={mapped:.1f} → "
                  f"№{app} в приложении / SPI {valve} | импульс {flash}/{args.flashes}",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=int, default=line_camera.TH,
                        help=f"порог отличия от фона, по умолчанию {line_camera.TH}")
    parser.add_argument("--duration-ms", type=float, default=10.0,
                        help="длительность одного импульса, по умолчанию 10 мс")
    parser.add_argument("--flashes", type=int, choices=range(1, 7), default=4,
                        help="число импульсов с интервалом 150 мс, по умолчанию 4")
    parser.add_argument("--dry-run", action="store_true", help="показывать выбор без SPI")
    args = parser.parse_args()
    if not 1 <= args.threshold <= 255:
        parser.error("--threshold должен быть в диапазоне 1..255")
    unit_ms = float(sorter.CFG["ms_per_duration_unit"]) or 1.0
    if not math.isfinite(unit_ms) or unit_ms <= 0:
        parser.error("sorting.ms_per_duration_unit должен быть положительным числом")
    if not math.isfinite(args.duration_ms) or not 0 < args.duration_ms <= valves.MAX_DURATION * unit_ms:
        parser.error(f"--duration-ms должен быть больше 0 и не более {valves.MAX_DURATION * unit_ms:g}")
    units = round(args.duration_ms / unit_ms)
    if units < 1:
        parser.error(f"--duration-ms слишком мал для единицы платы {unit_ms:g} мс")

    try:
        run(args, units, unit_ms)
    except KeyboardInterrupt:
        print("\nТест завершён.")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Тест остановлен: {exc}\n")


if __name__ == "__main__":
    main()
