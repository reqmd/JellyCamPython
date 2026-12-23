import argparse
import os
import random

import cv2
import yaml
from rknn.api import RKNN

from data_paths import dataset_dir
from modbus_ethernet.server.grain_input import foreground_area
from modbus_ethernet.server.model_input import detail_mode, enhance_rgb, train_area
from modbus_ethernet.server.model_paths import ROOT, MODELS, find_config, model_file
from modbus_ethernet.server.model_input import encode_model_color, model_color_space, ResizeSpec, resize_pad

def run_dir(config):
    folder = config.parent
    if folder in (ROOT, MODELS / 'legacy'):
        folder = MODELS / ('calib_' + config.stem)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def make_calib_list(image_root: str,
                    config_path: str,
                    out_txt: str | None = None,
                    calib_dir: str | None = None,
                    limit: int = 400):
    """Готовит калибровочный набор для INT8.

    Картинки прогоняются через resize_pad и сохраняются уже в размере входа
    модели. Если отдать toolkit'у оригиналы, он может привести их обычным
    ресайзом и исказит пропорции — статистика для квантизации соберётся
    не по тем данным, которые модель видит в работе.
    """
    config_path = find_config(config_path)
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    _, _, height, width = cfg['input_size']  # NCHW
    color_space = model_color_space(cfg.get('color_space', 'rgb'))

    spec = ResizeSpec.from_config(cfg)
    exts = {'.png', '.jpg', '.jpeg', '.bmp'}
    out_txt = out_txt or run_dir(config_path) / 'dataset.txt'
    calib_dir = calib_dir or run_dir(config_path) / 'calib'
    paths = []
    for root, _, files in os.walk(image_root):
        for name in files:
            if os.path.splitext(name)[1].lower() in exts:
                paths.append(os.path.join(root, name))

    if not paths:
        raise RuntimeError(f'не найдено изображений в {image_root}')

    paths.sort()
    random.seed(42)
    random.shuffle(paths)
    if limit < 1:
        raise ValueError('limit должно быть положительным')
    minimum = train_area(cfg.get('train_min_area', 0))
    detail = detail_mode(cfg.get('detail_mode', 'off'))
    print(f'INT8: площадь >= {minimum}, detail={detail}')

    os.makedirs(calib_dir, exist_ok=True)
    out_paths = []
    for src in paths:
        i = len(out_paths)
        if i >= limit:
            break
        image = cv2.imread(src, flags=cv2.IMREAD_COLOR)
        if image is None:
            print(f'пропущено (не читается): {src}')
            continue
        if minimum and foreground_area(image) < minimum:
            continue
        dst = os.path.abspath(os.path.join(calib_dir, f'{i:04d}.png'))
        padded = resize_pad(image, width, height, spec=spec)
        if color_space == 'lab' or detail != 'off':
            rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
            encoded = encode_model_color(enhance_rgb(rgb, detail), color_space)
            padded = cv2.cvtColor(encoded, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(dst, padded):
            raise IOError(f'не записан калибровочный файл {dst}')
        out_paths.append(dst)

    if not out_paths:
        raise RuntimeError('нет читаемых изображений для INT8-калибровки')
    with open(out_txt, 'w') as f:
        f.write('\n'.join(out_paths) + '\n')
    print(f'{out_txt}: {len(out_paths)} изображений {width}x{height} в {calib_dir}/')
    return out_txt


def convert_to_rknn(config_path: str,
                    quantize: bool = True,
                    dataset: str | None = None,
                    target: str = 'rk3588',
                    perf: bool = False) -> None:
    """Собирает .rknn из ONNX.

    perf=True измеряет время по слоям, но требует ПОДКЛЮЧЁННОЙ платы
    (init_runtime идёт на железо). На машине сборки оставляйте False.
    """
    config_path = find_config(config_path)
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    onnx_path = str(model_file(config_path, cfg['onnx']))
    rknn_path = str(model_file(config_path, cfg['rknn']))
    mean_values = cfg['mean_values']      # соответствуют ToTensor() без Normalize
    std_values = cfg['std_values']

    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f'нет ONNX: {onnx_path}')
    dataset = str(dataset or run_dir(config_path) / 'dataset.txt')
    if quantize and not os.path.exists(dataset):
        raise FileNotFoundError(
            f'нет {dataset} — сначала вызовите make_calib_list(<train dir>)'
        )

    os.makedirs(os.path.dirname(os.path.abspath(rknn_path)), exist_ok=True)

    rknn = RKNN(verbose=True)
    try:
        rknn.config(
            mean_values=mean_values,
            std_values=std_values,
            target_platform=target,
            # The PNG channels contain model input bytes in RGB or Lab order.
            quant_img_RGB2BGR=False,
        )

        print('--> загрузка ONNX')
        # inputs/input_size_list не передаём: форма входа в ONNX уже статическая
        # ([1,3,H,W] из train.py), а явное указание заставляет toolkit думать,
        # что модель надо обрезать, и он предупреждает об этом.
        if rknn.load_onnx(model=onnx_path) != 0:
            raise RuntimeError('load_onnx failed')

        print(f'--> построение RKNN (quantization={quantize})')
        if rknn.build(do_quantization=quantize,
                      dataset=dataset if quantize else None) != 0:
            raise RuntimeError('build failed')

        print('--> экспорт')
        if rknn.export_rknn(rknn_path) != 0:
            raise RuntimeError('export_rknn failed')

        if quantize:
            print('--> анализ точности квантизации')
            # косинусная близость выходов слоёв fp32 vs int8;
            # для последнего слоя ждём > 0.99. Работает на симуляторе,
            # плата не нужна.
            with open(dataset, 'r') as f:
                sample = f.readline().strip()
            try:
                rknn.accuracy_analysis(inputs=[sample], target=None)
            except Exception as e:
                print(f'accuracy_analysis пропущен: {e}')

        if perf:
            # Только при подключённой плате: eval_perf требует init_runtime.
            print('--> профилирование слоёв на устройстве')
            if rknn.init_runtime(target=target, perf_debug=True) != 0:
                raise RuntimeError('init_runtime failed — плата не подключена?')
            rknn.eval_perf()

        print('готово:', rknn_path)
    finally:
        rknn.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='INT8-калибровка и конвертация ONNX в RKNN')
    parser.add_argument('--config', required=True)
    parser.add_argument('--train-dir', default=dataset_dir("train"))
    parser.add_argument('--dataset', default=None,
                        help='путь к txt-списку; по умолчанию в каталоге модели')
    parser.add_argument('--calib-dir', default=None,
                        help='папка калибровочных изображений')
    parser.add_argument('--limit', type=int, default=400)
    parser.add_argument('--no-quantize', action='store_true')
    parser.add_argument('--perf', action='store_true')
    args = parser.parse_args()
    args.config = find_config(args.config)
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    _, _, h, w = cfg['input_size']
    color_space = model_color_space(cfg.get('color_space', 'rgb'))
    spec = ResizeSpec.from_config(cfg)
    run = run_dir(args.config)
    print(f'Калибровка {args.config} | {w}x{h} {color_space} | {spec}')
    dataset = str(os.path.abspath(args.dataset or run / 'dataset.txt'))
    calib_dir = str(os.path.abspath(args.calib_dir or run / 'calib'))
    args.train_dir = os.path.abspath(args.train_dir)
    # RKNN Toolkit also writes intermediate files in the working directory.
    os.chdir(run)
    if not args.no_quantize:
        make_calib_list(args.train_dir, config_path=args.config,
                        out_txt=dataset, calib_dir=calib_dir, limit=args.limit)
    convert_to_rknn(config_path=args.config, quantize=not args.no_quantize,
                    dataset=dataset, perf=args.perf)
