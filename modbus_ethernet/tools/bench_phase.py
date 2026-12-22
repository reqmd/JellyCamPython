"""Compare phase_rows backends on identical BGR8 blocks without opening the camera."""
import argparse
from time import perf_counter_ns, process_time_ns

import cv2
import numpy as np

from server import line_camera as lc
from server.sensor_correction import SensorCorrection, OUTPUT_MODE


def bench(frame, height, count, settings, mode="phase_rows"):
    if frame is None or not len(frame) or height < 2 or height % 2 or len(frame) % height or count <= 0:
        raise ValueError("Нужны целые порции SDK и положительное число повторов")
    blocks = frame.reshape(-1, height, frame.shape[1], 3)
    check = [SensorCorrection(dict(settings, mode=mode, phase_backend=name),
                              frame.shape[1], height) for name in ("python", "cpp")]
    def process(sensor, block):
        data = sensor.apply(block, stream=True)
        return sensor.align_output(data, stream=True) if sensor.output_rgb else data

    for i, block in enumerate(blocks):
        if not np.array_equal(process(check[0], block), process(check[1], block)):
            raise RuntimeError(f"Порция {i}: разные пиксели")
    def stats(s):
        return s.fixed, s.adjusted, s.rejected
    if stats(check[0]) != stats(check[1]):
        raise RuntimeError("Разные счётчики")
    print(f"{len(blocks)} порций по {frame.shape[1]}×{height}, пиксели совпали. "
          f"Принято пар {check[0].adjusted}, пропущено {check[0].rejected}")
    for name, sensor in zip(("python", "cpp"), check):
        for _ in range(100):
            process(sensor, blocks[0])
        times = np.empty(count)
        cpu = process_time_ns()
        for i in range(count):
            block = blocks[i % len(blocks)]
            t = perf_counter_ns()
            process(sensor, block)
            times[i] = (perf_counter_ns()-t)/1e3
        avg = (process_time_ns()-cpu)/count/1e3
        p50, p95, p99 = np.percentile(times, [50, 95, 99])
        print(f"{name:6} мкс/блок  p50={p50:.1f}  p95={p95:.1f}  p99={p99:.1f}  CPU среднее={avg:.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", help="00_sdk.png в хронологическом порядке")
    p.add_argument("--lines", type=int, default=lc.LINES)
    p.add_argument("--count", type=int, default=5000)
    p.add_argument("--threads", type=int, help="Число потоков OpenCV только в тесте")
    p.add_argument("--max-offset", type=int, help="Временный лимит вместо конфигурации")
    p.add_argument("--output-rgb", action="store_true", help="включить выходное совмещение RGB")
    args = p.parse_args()
    if args.threads is not None:
        cv2.setNumThreads(args.threads)
    print("Потоки OpenCV", cv2.getNumThreads())
    height = 2*args.lines
    if not 2 <= height <= 4096:
        p.error("Укажите LINES от 1 до 2048")
    if args.input:
        frame = cv2.imread(args.input, cv2.IMREAD_COLOR)
    else:
        print("Синтетический фон. Тест без WB, CCM и захвата.")
        frame = np.full((max(1,512//height)*height, lc.SENSOR_WIDTH, 3), (108,80,32), np.uint8)
        frame[::2] += 6
        frame[1::2] -= 6
        frame[:, 800:840] = (110,190,205)
    cfg = dict(lc._flat_settings().get("sensor_correction", {}))
    if args.max_offset is not None:
        cfg["max_offset"] = args.max_offset
    mode = OUTPUT_MODE if args.output_rgb else "phase_rows"
    print(mode, "max_offset =", cfg.get("max_offset", 32), "каналы", cfg.get("row_channels", "BGR"))
    bench(frame, height, args.count, cfg, mode)
