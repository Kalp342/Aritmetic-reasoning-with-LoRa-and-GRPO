"""Hold out supplied training questions without sharing hard multiplication factor pairs."""

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


PRODUCT_MINUS = re.compile(r'([0-9]+) \* ([0-9]+) - ([0-9]+)')


def group_key(row):
    expression = row['expression']
    if match := PRODUCT_MINUS.fullmatch(expression):
        return 'product-minus', tuple(sorted(match.groups()[:2]))
    return ''.join(character for character in expression if character in '+*()-'), expression


def partition(rows, seed, fraction):
    families = defaultdict(lambda: defaultdict(list))
    for row in rows:
        family, key = group_key(row)
        families[family][key].append(row)
    rng = random.Random(seed)
    heldout = set()
    for groups in (family for _, family in sorted(families.items())):
        keys = sorted(groups)
        rng.shuffle(keys)
        target = round(sum(map(len, groups.values())) * fraction)
        count = 0
        for key in keys:
            if count >= target:
                break
            heldout.update(row['id'] for row in groups[key])
            count += len(groups[key])
    fit = [row for row in rows if row['id'] not in heldout]
    holdout = [row for row in rows if row['id'] in heldout]
    return fit, holdout


def write_split(data, output, seed, fraction):
    with data.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    if not rows or any(not row.get('answer') for row in rows):
        raise ValueError('Expected labeled training questions')
    fit, holdout = partition(rows, seed, fraction)
    output.mkdir(parents=True, exist_ok=False)
    for name, examples in (('fit.csv', fit), ('internal_holdout.csv', holdout)):
        with (output / name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(examples)
    metadata = {'seed': seed, 'fraction': fraction, 'fit': dict(Counter(group_key(row)[0] for row in fit)),
                'internal_holdout': dict(Counter(group_key(row)[0] for row in holdout))}
    (output / 'split.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1049)
    parser.add_argument('--fraction', type=float, default=0.15)
    args = parser.parse_args()
    if not 0 < args.fraction < 1:
        parser.error('--fraction must lie between zero and one')
    write_split(args.data, args.output, args.seed, args.fraction)
