"""Count recorded decisions from pure batches, or simulate a threshold from replay.csv."""
import argparse
import csv
from pathlib import Path


def report(groups):
    for truth, name in enumerate(('Пшеница', 'Ячмень')):
        n = sum(groups[truth])
        if not n:
            raise ValueError(f'{name} — нет вырезок')
        print(f'{name}: класс 0 = {groups[truth][0]}, класс 1 = {groups[truth][1]}, '
              f'верно {groups[truth][truth]}/{n} ({100*groups[truth][truth]/n:.2f}%)')
    score = sum(groups[k][k] / sum(groups[k]) for k in (0, 1)) / 2
    print(f'Среднее по двум культурам = {100*score:.2f}%')


def recorded(wheat, barley):
    dirs = [wheat.resolve(), barley.resolve()]
    if dirs[0] == dirs[1] or dirs[0] in dirs[1].parents or dirs[1] in dirs[0].parents:
        raise ValueError('Нужны две отдельные папки чистых партий')
    groups = []
    for folder in dirs:
        if not folder.is_dir():
            raise ValueError(f'Нет папки {folder}')
        counts = [0, 0]
        for file in folder.rglob('*.png'):
            if file.parent.name not in ('0', '1') or file.parent == folder:
                raise ValueError(f'Ожидаются вырезки в подпапках 0 и 1, проверьте {file}')
            counts[int(file.parent.name)] += 1
        groups.append(counts)
    return groups


def replay(path, mode, threshold):
    groups = [[0, 0], [0, 0]]
    seen = set()
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            p0 = float(row[mode + '_p0'])
            if not 0 <= p0 <= 1 or row['truth'] not in ('0', '1') or row['file'] in seen:
                raise ValueError(f"Некорректная или повторная запись {row['file']}")
            seen.add(row['file'])
            label = int(row[mode]) if threshold is None else int(p0 < threshold)
            if label not in (0, 1):
                raise ValueError('Ожидаются классы 0 и 1')
            groups[int(row['truth'])][label] += 1
    return groups


def sweep(rows, min_area=100, min_confidence=0.0):
    """Decision only, no timing, tracking or pneumatic effects. Keep denominators fixed."""
    groups = [[r for r in rows if r['truth'] == k] for k in ('0', '1')]
    print('Кандидаты на отбой класса 0 / все вырезки своей культуры')
    print('Порог P(0)   Мин. площадь   Пшеница (0)           Ячмень (1)')
    for threshold in (None, .70, .80, .82, .85, .88, .90, .925, .95):
        for limit in (0, min_area):
            cells = []
            for group in groups:
                count = sum(r['area'] >= limit and r['original_p0'] >= min_confidence
                            and (r['original'] == '0' if threshold is None
                                 else r['original_p0'] >= threshold) for r in group)
                n = len(group)
                cells.append(f'{count}/{n} ({count/n:.2%})' if n else '—')
            print(f"{str(threshold or 'argmax'):<13}{limit:<15}{cells[0]:<22}{cells[1]}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wheat', type=Path)
    p.add_argument('--barley', type=Path)
    p.add_argument('--replay', type=Path)
    p.add_argument('--mode', choices=['original','mask','desat','tight','noblue','erode'])
    p.add_argument('--threshold', type=float)
    a = p.parse_args()
    try:
        if a.replay:
            if a.wheat or a.barley or not a.mode:
                p.error('для --replay нужен --mode без папок партий')
            if a.threshold is not None and not 0 < a.threshold < 1:
                p.error('порог должен быть между 0 и 1')
            report(replay(a.replay, a.mode, a.threshold))
        else:
            if not a.wheat or not a.barley or a.mode or a.threshold is not None:
                p.error('укажите --wheat и --barley либо --replay и --mode')
            report(recorded(a.wheat, a.barley))
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
