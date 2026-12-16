"""Find first-step values already present in the supplied training CSV."""

import json
import re

from trace_reward import ADD_PRODUCT, PARENS, PRODUCT_MINUS, SIMPLE, partial_fraction, reductions


def first_steps(rows):
    labels = {row['expression']: row['answer'] for row in rows}
    inverse = {}
    steps = {}
    for expression, answer in labels.items():
        match = SIMPLE.fullmatch(expression)
        if not match:
            continue
        left, operation, right = match.groups()
        steps[expression] = answer
        inverse[(operation, right, answer)] = left
        if operation in ('+', '*'):
            inverse[(operation, left, answer)] = right
    simple = set(steps)

    for expression, answer in labels.items():
        if match := PARENS.fullmatch(expression):
            left, right, factor = match.groups()
            step = labels.get(f'{left} - {right}') or inverse.get(('*', factor, answer))
        elif match := ADD_PRODUCT.fullmatch(expression):
            term, left, right = match.groups()
            step = (
                labels.get(f'{left} * {right}') or labels.get(f'{right} * {left}')
                or labels.get(f'{answer} - {term}') or inverse.get(('+', term, answer))
            )
        elif match := PRODUCT_MINUS.fullmatch(expression):
            left, right, term = match.groups()
            step = (
                labels.get(f'{left} * {right}') or labels.get(f'{right} * {left}')
                or labels.get(f'{answer} + {term}') or labels.get(f'{term} + {answer}')
                or inverse.get(('-', term, answer))
            )
        else:
            continue
        if step is not None:
            steps[expression] = step
    return steps, simple


def partial_steps(rows):
    steps, simple = first_steps(rows)
    labels = {row['expression']: row['answer'] for row in rows}
    for expression in labels:
        match = PRODUCT_MINUS.fullmatch(expression)
        if not match:
            continue
        left, right, _ = match.groups()
        if len(left) != 2 or len(right) != 2:
            continue
        for side, other, split in (('R', left, right), ('L', right, left)):
            known = [labels.get(f'{other} * {digit}') or labels.get(f'{digit} * {other}') for digit in split]
            if all(value is not None for value in known):
                steps[expression] = f'{side} {known[0]} {known[1]}'
                break
    return steps, simple


def load_verified_steps(path, rows, kind):
    provided = {row['expression'] for row in rows}
    sampled = json.loads(path.read_text(encoding='utf-8'))
    for expression, step in sampled.items():
        if expression not in provided or not PRODUCT_MINUS.fullmatch(expression):
            raise ValueError(f'Sampled step has no matching provided training expression: {expression!r}')
        reduction = reductions(expression)
        if kind == 'partial':
            valid = partial_fraction(f'STEP: {step}', reduction) == 1.0
        else:
            valid = re.fullmatch(r'[0-9]{1,6}', step) and int(step) == reduction[0][-1]
        if not valid:
            raise ValueError(f'Invalid sampled training prefix for {expression!r}')
    return sampled
