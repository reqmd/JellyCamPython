"""Разовая запись зерна для tools.correction_trial. Запуск из modbus_ethernet.
Остановить основной сервер и camera-web. Сохранить пустыми опорные окна.
Пример: python3 -m tools.grain_wait --out runs/grains02
"""
import argparse
import time
from collections import deque
from ctypes import create_string_buffer
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from server import line_camera as lc
from tools.correction_trial import compare

LEFT, STOP = 576, 1472


def acquire(cam):
    shape = cam.height, cam.width, cam.channels
    buf = create_string_buffer(int(np.prod(shape)))
    arr = np.frombuffer(buf, np.uint8).reshape(shape)
    while True:
        rc = cam.ksj.KSJ_CaptureRgbData(lc.IDX, buf)
        if rc != 0:
            raise lc.CameraError(f"Ошибка захвата SDK {rc}. Серия остановлена.")
        yield (arr[::-1] if lc.FLIP_PIECES else arr).copy()


def wait_frame(pieces, height, threshold=20, wait=30, target=None):
    """Порции BGR в хронологическом порядке. Строки сохраняются без коррекции."""
    for _ in range(lc.SKIP_PIECES):
        next(pieces)
    # Независимый фон для каждой фазы порции. Канал G содержит сильную сетку.
    before = (128 + height - 1) // height
    after = (1920 + height - 1) // height
    warmup = [next(pieces) for _ in range(max(8, 3 * before))]
    history = deque(warmup[-before:], maxlen=before)
    ref = np.rint(np.mean([p[:, LEFT:STOP, ::2] for p in warmup], axis=0)).astype(np.int16)
    what = (f"мишень (полоса анализа X {target[0]}–{target[1]-1})" if target
            else f"зёрна в центр (X {LEFT}–{STOP-1})")
    print(f"ГОТОВО. Подайте {what}. Ожидание {wait:g} с.", flush=True)
    end = time.monotonic() + wait
    last = np.zeros((1, STOP-LEFT), np.uint8)
    while time.monotonic() < end:
        p = next(pieces)
        d = np.abs(p[:, LEFT:STOP, ::2] - ref)
        mask = np.maximum(d[:, :, 0], d[:, :, 1]) >= threshold
        both = np.vstack((last, mask[:-1])) & mask
        # На двух последовательных строках изменилось хотя бы 6 соседних пикселей.
        hits = cv2.boxFilter(both, -1, (6, 1), normalize=False, borderType=cv2.BORDER_CONSTANT)
        if hits.max() == 6:
            result = [*history, p]
            for _ in range(after):
                result.append(next(pieces))
            return np.concatenate(result)
        last = mask[-1:].astype(np.uint8)
        history.append(p)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Новая папка результатов")
    parser.add_argument("--wait", type=float, default=30, help="Ожидать до 30 секунд по умолчанию")
    parser.add_argument("--threshold", type=int, default=20, help="Порог изменения B или R")
    parser.add_argument("--max-offset", type=int, default=32, help="Лимит поправки для сравнения 0–64")
    parser.add_argument("--target", type=int, nargs=2, metavar=("LEFT","STOP"),
                        help="Измерить сдвиг R и B на движущейся нейтральной мишени")
    args = parser.parse_args()
    if args.target:
        l, r = args.target
        if not LEFT <= l < r <= STOP or r-l < 64:
            parser.error(f"Нужна полоса от 64 пикселей внутри [{LEFT},{STOP})")
        windows = lc._flat_settings().get("sensor_correction", {}).get("windows", [])
        if any(l < b and r > a for a,b in windows):
            parser.error("Область анализа пересекает опорные окна")
    if not 0 <= args.max_offset <= 64:
        parser.error("--max-offset от 0 до 64")
    if not 1 <= args.wait <= 600 or not 1 <= args.threshold <= 255:
        parser.error("Допустимы --wait 1…600 и --threshold 1…255")
    folder = args.out or Path("runs") / datetime.now().strftime("grains_%Y%m%d_%H%M%S_%f")
    if folder.exists():
        parser.error(f"Уже существует {folder}. Выберите новую папку.")
    print("Лимит max_offset для phase_rows", args.max_offset)
    print("Оставьте пустой фон до сообщения ГОТОВО.", flush=True)
    cam = lc.LineCamera()
    cam.open()
    try:
        if cam.width != 2048 or cam.height < 2 or cam.height % 2 or cam.channels != 3:
            parser.error("Ожидалась порция BGR24 шириной 2048 с чётной высотой")
        cam._load_flat()
        frame = wait_frame(acquire(cam), cam.height, args.threshold, args.wait, args.target)
    finally:
        cam.close()
    if frame is None:
        raise SystemExit("Нет срабатывания. Файлы не созданы. Проверьте зону подачи и порог.")
    folder.mkdir(parents=True, exist_ok=False)
    print("Сохранение", len(frame), "строк в", folder.resolve(), flush=True)
    compare(cam, frame, folder, args.target, max_offset=args.max_offset)


if __name__ == "__main__":
    main()
