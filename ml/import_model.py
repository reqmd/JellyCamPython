"""Copy one local model into a portable run folder without removing any source files."""
import argparse
from pathlib import Path
import shutil
import tempfile
import yaml

from data_paths import ROOT
from modbus_ethernet.server.model_paths import MODELS, find_config, model_file, output_config


def import_run(config, name):
    if not name or Path(name).name != name or name in ('.', '..', 'legacy'):
        raise ValueError('Задайте простое имя запуска без пути')
    source = find_config(config, ROOT)
    target = output_config(name + '.yaml')
    if target.parent.exists():
        raise FileExistsError(target.parent)
    cfg = yaml.safe_load(source.read_text(encoding='utf-8'))
    files = {}
    for field in ('torch', 'onnx', 'rknn'):
        if not cfg.get(field):
            continue
        original = model_file(source, cfg[field])
        if original.is_file():
            files[field] = original
        else:
            print(f'Отсутствует {original}')
    if 'rknn' not in files and 'onnx' not in files:
        raise FileNotFoundError('Нет ни ONNX, ни RKNN. Проверьте YAML и наличие весов')
    MODELS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
        folder = Path(tmp) / 'model'
        folder.mkdir()
        for field in ('torch', 'onnx', 'rknn'):
            if field in files:
                shutil.copy2(files[field], folder / files[field].name)
                cfg[field] = files[field].name
            elif field == 'rknn':
                cfg[field] = files['onnx'].stem + '.rknn'
                print('Для запуска на плате сконвертируйте ONNX')
            else:
                cfg.pop(field, None)
        (folder / target.name).write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')
        folder.rename(target.parent)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    print(import_run(args.config, args.name))
