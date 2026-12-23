"""Офлайн-проверка модели на вырезках с известными метками, без камеры и клапанов."""

import argparse
import csv
import hashlib
from contextlib import contextmanager
from pathlib import Path
import os
import random
import time

import cv2
import numpy as np
import yaml

from data_paths import dataset_dir
from modbus_ethernet.server.model_input import encode_model_color, model_color_space, ResizeSpec, resize_pad

from modbus_ethernet.server.model_paths import find_config, model_file
from modbus_ethernet.server.grain_input import foreground_area
from modbus_ethernet.server.model_input import detail_mode, enhance_rgb, train_area
from modbus_ethernet.tools.grain_report import sweep

# ---------------------------------------------------------------- настройки
TEST_DIR = dataset_dir("test")   # папка с подпапками-классами
N_SAMPLES = 12                             # 0 или None -> вся папка
SEED = 0
WARMUP = 10
# ---------------------------------------------------------------------------


def preprocess(path: str, width: int, height: int | None = None, color_space='rgb',
               spec=ResizeSpec(), *, with_area=False, prepare=None, detail='off'):
    """Файл -> (вход NPU [1,H,W,3] uint8 RGB/Lab, картинка BGR для превью).

    В NPU идёт uint8 БЕЗ деления на 255: нормализацию выполняет сам NPU
    по mean_values/std_values, заданным при сборке модели.
    """
    bgr = cv2.imread(path, flags=cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f'не читается: {path}')

    padded = resize_pad(bgr, width, height, spec=spec)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    if prepare is not None:
        native = prepare(bgr, width, height, spec.cap)[0]
        if not np.array_equal(native, rgb):
            diff = int(np.abs(native.astype(np.int16) - rgb).max())
            raise RuntimeError(f'Вход Python и C++ отличается до {diff} уровней: {path}')
        rgb = native
    rgb = enhance_rgb(rgb, detail)
    result = np.expand_dims(encode_model_color(rgb, color_space), 0), rgb[:, :, ::-1].copy()
    return (*result, foreground_area(bgr)) if with_area else result


@contextmanager
def runtime(backend, model, cfg):
    if backend == 'onnx':
        import onnxruntime as ort
        session = ort.InferenceSession(model, providers=['CPUExecutionProvider'])
        name = session.get_inputs()[0].name
        mean = np.asarray(cfg['mean_values'], np.float32).reshape(1, 1, 1, 3)
        std = np.asarray(cfg['std_values'], np.float32).reshape(1, 1, 1, 3)
        def run(inp):
            x = ((inp.astype(np.float32) - mean) / std).transpose(0, 3, 1, 2)
            return session.run(None, {name: np.ascontiguousarray(x)})
        yield run
    elif backend == 'cpp':
        from modbus_ethernet.server.backends.cpp_rknn_backend import CppRKNN
        engine = CppRKNN(model, 0)
        try:
            yield lambda inp: engine.inference(inputs=[inp])
        finally:
            engine.close()
    else:
        from rknnlite.api import RKNNLite
        engine = RKNNLite()
        try:
            if engine.load_rknn(model) != 0:
                raise RuntimeError('load_rknn failed')
            if engine.init_runtime(core_mask=RKNNLite.NPU_CORE_0) != 0:
                raise RuntimeError('init_runtime failed')
            yield lambda inp: engine.inference(inputs=[inp])
        finally:
            engine.release()


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def collect_samples(test_dir, n, classes, wheat=None, barley=None):
    exts = {'.png', '.jpg', '.jpeg', '.bmp'}
    samples = []
    if wheat is not None:
        a, b = wheat.resolve(), barley.resolve()
        if a == b or a in b.parents or b in a.parents or sorted(classes) != ['0', '1']:
            raise ValueError('Нужны две отдельные папки и классы 0, 1')
        roots = [(a, '0'), (b, '1')]
    else:
        roots = [(Path(test_dir) / name, name) for name in classes]
    for root, name in roots:
        # Only the batch is ground truth. Nested prediction directories are ignored as labels.
        files = sorted(p for p in (root.rglob('*.png') if wheat else root.glob('*'))
                       if p.is_file() and p.suffix.lower() in exts)
        if not files:
            raise RuntimeError(f'нет вырезок класса {name} в {root}')
        samples.extend((str(p), name) for p in files)
    random.Random(SEED).shuffle(samples)
    return samples[:n] if n else samples


def make_grid(previews, labels, cell=96, cols=6):
    rows = (len(previews) + cols - 1) // cols
    grid = np.full((rows * cell, cols * cell, 3), 30, dtype=np.uint8)
    for i, (img, (text, ok)) in enumerate(zip(previews, labels)):
        r, c = divmod(i, cols)
        # Превью не растягиваем в квадрат: сохраняем пропорции 32x16.
        ih, iw = img.shape[:2]
        scale = min(cell / iw, cell / ih)
        tw, th = max(1, round(iw * scale)), max(1, round(ih * scale))
        tile = np.full((cell, cell, 3), 30, dtype=np.uint8)
        y0, x0 = (cell - th) // 2, (cell - tw) // 2
        tile[y0:y0 + th, x0:x0 + tw] = cv2.resize(
            img, (tw, th), interpolation=cv2.INTER_NEAREST)
        color = (80, 220, 80) if ok else (60, 60, 230)
        cv2.rectangle(tile, (0, 0), (cell - 1, cell - 1), color, 2)
        cv2.putText(tile, text, (4, cell - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.32, color, 1, cv2.LINE_AA)
        grid[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = tile
    return grid


def stats(name: str, samples_us) -> None:
    arr = np.asarray(samples_us, dtype=np.float64)
    print(f'{name:<16} среднее {arr.mean():9.1f} мкс   медиана {np.median(arr):9.1f}   '
          f'мин {arr.min():9.1f}   макс {arr.max():9.1f}')


def main():
    parser = argparse.ArgumentParser(description='Сравнение ONNX и RKNN на вырезках')
    parser.add_argument('--config', required=True)
    parser.add_argument('--backend', choices=('lite', 'cpp', 'onnx'), default='lite')
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--detail', choices=('off', 'mild'), help='A/B на тех же весах, только для теста')
    parser.add_argument('--min-area', type=int, default=None)
    parser.add_argument('--min-confidence', type=float, default=0.0)
    parser.add_argument('--wheat', type=Path)
    parser.add_argument('--barley', type=Path)
    parser.add_argument('--test-dir')
    parser.add_argument('--samples', type=int, default=N_SAMPLES,
                        help='количество примеров; 0 — все изображения')
    parser.add_argument('--grid',
                        help='файл предпросмотра; пустая строка — не сохранять')
    args = parser.parse_args()
    if args.wheat and args.test_dir:
        parser.error('используйте --test-dir либо две чистые партии')
    if bool(args.wheat) != bool(args.barley):
        parser.error('нужны одновременно --wheat и --barley')
    if args.samples < 0 or (args.min_area is not None and args.min_area < 1) or not 0 <= args.min_confidence <= 1:
        parser.error('проверьте --samples, --min-area, --min-confidence')
    if args.csv and args.csv.exists():
        parser.error(f'CSV уже существует: {args.csv}')
    args.config = find_config(args.config)
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    _, _, height, width = cfg['input_size']
    color_space = model_color_space(cfg.get('color_space', 'rgb'))
    classes = list(map(str, cfg['classes']))
    spec = ResizeSpec.from_config(cfg)
    trained_detail = detail_mode(cfg.get('detail_mode', 'off'))
    detail = args.detail or trained_detail
    minimum = args.min_area or train_area(cfg.get('train_min_area', 0)) or 100
    print(f'detail в YAML={trained_detail}, тест={detail}, проверка площади >= {minimum}')
    model_path = str(model_file(args.config, cfg['onnx' if args.backend == 'onnx' else 'rknn']))

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f'нет модели: {model_path}')

    samples = collect_samples(args.test_dir or TEST_DIR, args.samples, classes, args.wheat, args.barley)

    prepare = None
    if args.backend == 'cpp':
        from modbus_ethernet.server.backends.cpp_prepare_backend import CppPrepare
        prepare = CppPrepare()
    with runtime(args.backend, model_path, cfg) as infer:
        print(f'модель: {model_path} | {spec}')
        print(f'классы: {classes}   вход: {width}x{height} {color_space.upper()}')
        print(f'картинок: {len(samples)}\n')

        warm_input, _ = preprocess(samples[0][0], width, height, color_space, spec, detail=detail)
        for _ in range(WARMUP):
            infer(warm_input)

        previews, labels, correct = [], [], 0
        confusion = {true: {pred: 0 for pred in classes} for true in classes}
        pre_us, inf_us = [], []

        rows = []
        for path, true_class in samples:
            t0 = time.perf_counter_ns()
            npu_input, preview, area = preprocess(path, width, height, color_space, spec, with_area=True, prepare=prepare, detail=detail)
            t1 = time.perf_counter_ns()
            out = infer(npu_input)
            t2 = time.perf_counter_ns()

            pre_us.append((t1 - t0) / 1e3)
            inf_us.append((t2 - t1) / 1e3)

            logits = np.asarray(out[0], dtype=np.float64).ravel()
            if len(logits) != len(classes) or not np.isfinite(logits).all():
                raise ValueError('Проверьте выход модели и классы в YAML')
            idx = int(np.argmax(logits))
            probs = softmax(logits)
            pred_class, conf = classes[idx], float(probs[idx])

            ok = pred_class == true_class
            correct += ok
            confusion[true_class][pred_class] += 1
            print(f'{"OK " if ok else "ERR"}  {os.path.basename(path):<24} '
                  f'истина={true_class:<10} предсказано={pred_class:<10} '
                  f'p={conf:.3f}   препроц {pre_us[-1]:8.1f} мкс   '
                  f'инференс {inf_us[-1]:8.1f} мкс')

            rows.append(dict(file=path, truth=true_class, original=pred_class,
                             original_p0=float(probs[classes.index('0')]) if '0' in classes else '',
                             area=area, detail=detail, config=str(args.config), model=model_path, backend=args.backend,
                             tensor=hashlib.sha256(npu_input.tobytes()).hexdigest(),
                             shape='x'.join(map(str, npu_input.shape))))
            if args.grid and len(previews) < 60:
                previews.append(preview)
                labels.append((f'{pred_class} {conf:.2f}', ok))

        print(f'\nверно: {correct}/{len(samples)}  ({correct / len(samples):.1%})')
        print('Матрица ошибок: строки — истина, столбцы — предсказано')
        print(' '*12 + ' '.join(f'{p:>9}' for p in classes))
        for true in classes:
            print(f'{true:>12}' + ' '.join(f'{confusion[true][p]:>9}' for p in classes))
        if '0' in confusion and '1' in classes:
            print(f'ОШИБКИ класс 0 -> 1: {confusion["0"]["1"]}')

            print(f'ОШИБКИ класс 1 -> 0: {confusion["1"]["0"]}')
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open('x', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f'CSV: {args.csv}')
        if sorted(classes) == ['0', '1']:
            for truth in ('0', '1'):
                for tiny in (True, False):
                    part = [r for r in rows if r['truth'] == truth and (r['area'] < minimum) == tiny]
                    errors = sum(r['original'] != truth for r in part)
                    print(f"Класс {truth}, площадь {'<' if tiny else '>='} {minimum}: "
                          f"ошибок {errors} из {len(part)}")
            sweep(rows, minimum, args.min_confidence)

        print(f'\n--- время ({args.backend}, включая чтение PNG и контроль входа) ---')
        stats('препроцессинг', pre_us)
        stats('инференс', inf_us)
        total = float(np.mean(pre_us) + np.mean(inf_us))
        print(f'{"итого":<16} среднее {total:9.1f} мкс   ({1e6 / total:.0f} FPS)')

        if args.grid:
            cv2.imwrite(args.grid, make_grid(previews, labels))
            print(f'\nпревью: {args.grid}')


if __name__ == '__main__':
    main()