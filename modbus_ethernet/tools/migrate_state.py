"""Скопировать локальную калибровку и координаты в state/."""

import argparse
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from server.paths import CALIBRATION_DIR, SERVER_DIR, STATE_DIR


def copy_if_absent(source, target):
    if not source.is_file() or target.exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False) as out:
            temp = Path(out.name)
            with source.open("rb") as inp:
                shutil.copyfileobj(inp, out)
        shutil.copystat(source, temp)
        try:
            os.link(temp, target)
        except FileExistsError:
            return False
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return True


def migrate(source):
    pairs = [(source / name, STATE_DIR / name)
             for name in ("valves.json", "capture.png")]
    pairs.extend((source / name, CALIBRATION_DIR / name)
                 for name in ("background.npy", "background_rows.npy",
                              "background_rows_flip.npy", "dark.npy", "flat.npy"))
    pairs.extend((path, STATE_DIR / path.relative_to(source))
                 for path in (source / "warmup").rglob("*") if path.is_file())

    copied = 0
    for old, new in pairs:
        if copy_if_absent(old, new):
            print(f"{old} → {new}")
            copied += 1
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SERVER_DIR,
                        help="папка со старыми файлами или их резервной копией")
    args = parser.parse_args()
    if not args.source.is_dir():
        parser.error(f"каталог не найден: {args.source}")
    try:
        print(f"Скопировано файлов: {migrate(args.source)}")
    except OSError as exc:
        parser.exit(1, f"Ошибка копирования: {exc}\n")


if __name__ == "__main__":
    main()
