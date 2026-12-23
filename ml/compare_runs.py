"""Compare two ml/test.py reports on identical binary-class inputs."""
import argparse
import csv
from collections import defaultdict


def load(path):
    by_input = defaultdict(list)
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            p = float(row['original_p0'])
            if not 0 <= p <= 1 or row['truth'] not in ('0','1') or row['original'] not in ('0','1'):
                raise ValueError(f'Некорректная метка или P(0) в {path}')
            key = (row['truth'], row['shape'], row['tensor'])
            by_input[key].append((p, row['original']))
    if not by_input:
        raise ValueError('Нет данных')
    return by_input


def compare(a, b, threshold=None):
    left, right = load(a), load(b)
    if left.keys() != right.keys() or any(len(left[k]) != len(right[k]) for k in left):
        raise ValueError('Разные входные тензоры, метки или число повторов. Проверьте YAML, PNG и OpenCV.')
    for truth in ('0', '1'):
        count = flips = fixed = lost = 0
        delta = 0.
        for key in left:
            if key[0] != truth:
                continue
            for (p, x), (q, y) in zip(sorted(left[key]), sorted(right[key])):
                if threshold is not None:
                    x, y = str(int(p < threshold)), str(int(q < threshold))
                count += 1
                delta += abs(p - q)
                flips += x != y
                fixed += x != truth and y == truth
                lost += x == truth and y != truth
        if count:
            print(f'Класс {truth}, решений изменилось {flips}/{count} ({flips/count:.2%}), '
                  f'исправлено {fixed}, новых ошибок {lost}, среднее |ΔP(0)| {delta/count:.5f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first')
    parser.add_argument('second')
    parser.add_argument('--threshold', type=float)
    args = parser.parse_args()
    if args.threshold is not None and not 0 < args.threshold < 1:
        parser.error('Порог должен быть между 0 и 1')
    compare(args.first, args.second, args.threshold)
