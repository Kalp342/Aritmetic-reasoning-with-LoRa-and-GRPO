"""Score validation predictions or verify a test CSV against its generation traces."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from reward import INVALID, parse_answer


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames
    ids = [row['id'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f'Duplicate IDs in {path}')
    return fields, rows


def check_predictions(reference, predictions):
    _, expected = read_csv(reference)
    fields, actual = read_csv(predictions)
    if fields != ['id', 'answer']:
        raise ValueError(f'Expected id,answer columns in {predictions}')
    if [row['id'] for row in expected] != [row['id'] for row in actual]:
        raise ValueError(f'IDs in {predictions} do not match {reference} in order')
    return expected, actual


def validation(reference, predictions):
    expected, actual = check_predictions(reference, predictions)
    correct = defaultdict(int)
    totals = defaultdict(int)
    invalid = defaultdict(int)
    for row, prediction in zip(expected, actual):
        answer = int(prediction['answer'])
        for group in ('overall', row['difficulty']):
            totals[group] += 1
            correct[group] += int(row['answer']) == answer
            invalid[group] += answer == INVALID
    return {
        group: {'accuracy': correct[group] / count, 'correct': correct[group], 'n': count, 'invalid': invalid[group]}
        for group, count in totals.items()
    }


def submission(reference, predictions, traces):
    _, actual = check_predictions(reference, predictions)
    with traces.open(encoding='utf-8') as stream:
        completions = [json.loads(line) for line in stream]
    if [row['id'] for row in actual] != [trace['id'] for trace in completions]:
        raise ValueError('Trace IDs do not match the submission in order')
    invalid = 0
    for row, trace in zip(actual, completions):
        answer = int(row['answer'])
        if answer != trace['prediction'] or answer != parse_answer(trace['completion']):
            raise ValueError(f"Answer differs from the completion for ID {row['id']}")
        invalid += answer == INVALID
    return {'rows': len(actual), 'invalid': invalid}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('predictions', nargs='+', type=Path)
    parser.add_argument('--traces', type=Path)
    args = parser.parse_args()
    if args.traces and len(args.predictions) != 1:
        parser.error('Provide exactly one submission CSV when using --traces')
    for path in args.predictions:
        result = submission(args.reference, path, args.traces) if args.traces else validation(args.reference, path)
        print(json.dumps({'predictions': str(path), **result}))
