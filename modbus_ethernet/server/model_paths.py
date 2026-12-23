"""Paths shared by training, conversion, offline replay and the live server."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'artifacts' / 'models'


def output_config(name):
    """A plain filename creates a run folder. Honour explicit custom directories."""
    path = Path(name).expanduser()
    if path.suffix.lower() not in ('.yaml', '.yml') or path.stem in ('.', '..', 'legacy'):
        raise ValueError('Ожидается имя эксперимента с расширением .yaml или .yml')
    if path.parent == Path('.'):
        path = MODELS / path.stem / path.name
    return path.resolve()


def find_config(value, base=None):
    path = Path(value).expanduser()
    direct = ((Path.cwd() if base is None else Path(base)) / path).resolve()
    if direct.is_file():
        return direct
    candidates = []
    if not path.is_absolute() and path.parent == Path('.'):
        candidates.extend((MODELS / path.stem / path.name, MODELS / 'legacy' / path.name,
                           ROOT / path.name))
    elif direct.parent == ROOT:
        # Existing config.json may still say ../models_mask_new.yaml.
        candidates.append(MODELS / 'legacy' / path.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f'Нет YAML модели: {direct}. Проверьте путь относительно {MODELS}')


def model_file(config, value):
    # An absolute path replaces the parent per pathlib semantics.
    return (Path(config).resolve().parent / Path(value).expanduser()).resolve()
