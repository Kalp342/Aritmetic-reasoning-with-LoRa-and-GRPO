"""Verify equations written for the provided training prompts during GRPO."""

import operator
import re

from reward import INVALID, parse_answer


OPERATIONS = {'+': operator.add, '-': operator.sub, '*': operator.mul}
ATOM = r'-?[0-9]{1,6}'
EQUATION = re.compile(rf'(?<![0-9])({ATOM})[ \t]*([+*\-])[ \t]*({ATOM})[ \t]*=[ \t]*({ATOM})(?![0-9])')
STEP = re.compile(rf'^[ \t]*STEP:[ \t]*({ATOM})[ \t]*$', re.MULTILINE | re.IGNORECASE)
PARTIAL = re.compile(rf'^[ \t]*STEP:[ \t]*([LR])[ \t]+({ATOM})[ \t]+({ATOM})[ \t]*$', re.MULTILINE | re.IGNORECASE)
TAIL = re.compile(r'^[ \t]*TAIL:[ \t]*([0-9])[ \t]*$', re.MULTILINE | re.IGNORECASE)
FRONT = re.compile(rf'^[ \t]*FRONT:[ \t]*({ATOM})[ \t]*$', re.MULTILINE | re.IGNORECASE)
LOW = re.compile(r'^[ \t]*LOW:[ \t]*([0-9]{2})[ \t]*$', re.MULTILINE | re.IGNORECASE)
HIGH = re.compile(rf'^[ \t]*HIGH:[ \t]*({ATOM})[ \t]*$', re.MULTILINE | re.IGNORECASE)
PRODUCT_PARTS = re.compile(rf'^[ \t]*STEP:[ \t]*([0-9]{{2}})[ \t]+({ATOM})[ \t]*$', re.MULTILINE | re.IGNORECASE)
FULL_PRODUCT = re.compile(rf'^[ \t]*PRODUCT:[ \t]*({ATOM})[ \t]*$', re.MULTILINE | re.IGNORECASE)
SIMPLE = re.compile(r'([0-9]+) ([+*\-]) ([0-9]+)')
PARENS = re.compile(r'\(([0-9]+) - ([0-9]+)\) \* ([0-9]+)')
ADD_PRODUCT = re.compile(r'([0-9]+) \+ ([0-9]+) \* ([0-9]+)')
PRODUCT_MINUS = re.compile(r'([0-9]+) \* ([0-9]+) - ([0-9]+)')


def equation(left, op, right):
    return left, op, right, OPERATIONS[op](left, right)


def reductions(expression):
    """Return the required standard-order reductions of one training expression."""
    if match := SIMPLE.fullmatch(expression):
        left, op, right = match.groups()
        return (equation(int(left), op, int(right)),)
    if match := PARENS.fullmatch(expression):
        left, right, factor = map(int, match.groups())
        first = equation(left, '-', right)
        second = equation(first[-1], '*', factor)
    elif match := ADD_PRODUCT.fullmatch(expression):
        term, left, right = map(int, match.groups())
        first = equation(left, '*', right)
        second = equation(term, '+', first[-1])
    elif match := PRODUCT_MINUS.fullmatch(expression):
        left, right, term = map(int, match.groups())
        first = equation(left, '*', right)
        second = equation(first[-1], '-', term)
    else:
        raise ValueError(f'Unsupported training expression: {expression!r}')
    return first, second


def proof_options(reduction):
    """Allow a product to be established by its two place-value products."""
    first, *rest = reduction
    left, op, right, _ = first
    if op != '*' or left < 10 or right < 10:
        yield reduction, 1.0
        return
    yield reduction, 0.65
    for operand, factor in ((left, right), (right, left)):
        tens, units = divmod(factor, 10)
        if units == 0:
            continue
        top = equation(operand, '*', tens * 10)
        bottom = equation(operand, '*', units)
        total = equation(top[-1], '+', bottom[-1])
        yield (top, bottom, total, *rest), 1.0
        yield (bottom, top, total, *rest), 1.0


def proof_fraction(text, reduction):
    written = [(int(left), op, int(right), int(result)) for left, op, right, result in EQUATION.findall(text)]
    best = 0.0
    for expected, weight in proof_options(reduction):
        matched = 0
        for left, op, right, result in written:
            wanted = expected[matched]
            exact = (left, op, right, result) == wanted
            commuted = op in ('+', '*') and (right, op, left, result) == wanted
            if exact or commuted:
                matched += 1
                if matched == len(expected):
                    break
        best = max(best, weight * matched / len(expected))
    return best


def step_fraction(text, reduction):
    if len(reduction) == 1:
        return 0.0
    steps = STEP.findall(text)
    if len(steps) != 1:
        return 0.0
    correct = reduction[0][-1]
    relative_error = abs(int(steps[0]) - correct) / max(10, abs(correct))
    return 1.0 / (1.0 + 10.0 * relative_error)


def partial_fraction(text, reduction):
    left, operation, right, _ = reduction[0]
    if operation != '*' or not (10 <= left < 100 and 10 <= right < 100):
        return 0.0
    matches = PARTIAL.findall(text)
    if len(matches) != 1:
        return 0.0
    side, high, low = matches[0]
    other, split = (left, right) if side.upper() == 'R' else (right, left)
    tens, ones = divmod(split, 10)
    expected = (other * tens, other * ones)
    errors = [abs(int(value) - target) / max(10, abs(target)) for value, target in zip((high, low), expected)]
    return sum(1.0 / (1.0 + 10.0 * error) for error in errors) / len(errors)


def equation_reward(completions, answer, expression, **kwargs):
    scores = []
    for completion, label, prompt in zip(completions, answer, expression):
        text = completion[0]['content'] if isinstance(completion, list) else completion
        prediction = parse_answer(text)
        reduction = reductions(prompt)
        fraction = max(proof_fraction(text, reduction), step_fraction(text, reduction), partial_fraction(text, reduction))
        if prediction == int(label):
            score = 1.0 if len(reduction) == 1 else 0.8 + 0.2 * fraction
        else:
            score = 0.18 * fraction
            if prediction != INVALID:
                relative_error = abs(prediction - int(label)) / max(10, abs(int(label)))
                score += 0.07 + 0.08 / (1.0 + 10.0 * relative_error)
        scores.append(score)
    return scores


def decimal_agreement(prediction, target):
    left = str(abs(prediction))[::-1]
    right = str(abs(target))[::-1]
    aligned = sum(a == b for a, b in zip(left, right)) / max(len(left), len(right))
    relative_error = abs(prediction - target) / max(10, abs(target))
    return 0.65 * aligned + 0.35 / (1.0 + 10.0 * relative_error)


def column_reward(completions, answer, expression, **kwargs):
    scores = []
    for completion, target, question in zip(completions, answer, expression):
        factors = PRODUCT_MINUS.fullmatch(question)
        if not factors or any(len(factors[index]) != 2 for index in (1, 2)):
            scores.extend(equation_reward([completion], [target], [question]))
            continue

        text = completion[0]['content'] if isinstance(completion, list) else completion
        target = int(target)
        high, low = divmod(target, 10)
        tails, fronts = TAIL.findall(text), FRONT.findall(text)
        tail = float(len(tails) == 1 and int(tails[0]) == low)
        front = decimal_agreement(int(fronts[0]), high) if len(fronts) == 1 else 0.0
        partial = partial_fraction(text, reductions(question))
        working = 0.12 * partial + 0.10 * tail + 0.12 * front
        prediction = parse_answer(text)
        if prediction == target:
            scores.append(0.66 + working)
        elif prediction != INVALID:
            scores.append(0.02 + working + 0.26 * decimal_agreement(prediction, target))
        else:
            scores.append(working)
    return scores


def borrow_reward(completions, answer, expression, **kwargs):
    scores = []
    for completion, target, question in zip(completions, answer, expression):
        factors = PRODUCT_MINUS.fullmatch(question)
        subtraction = SIMPLE.fullmatch(question)
        if factors and all(len(factors[index]) == 2 for index in (1, 2)):
            product = reductions(question)[0][-1]
        elif subtraction and subtraction[2] == '-':
            product = int(subtraction[1])
        else:
            scores.extend(equation_reward([completion], [target], [question]))
            continue
        text = completion[0]['content'] if isinstance(completion, list) else completion
        target = int(target)
        high, low = divmod(target, 100)
        steps, lows, highs = STEP.findall(text), LOW.findall(text), HIGH.findall(text)
        step = 0.0
        if len(steps) == 1:
            generated_product = int(steps[0])
            step = 1.0 if generated_product == product else 0.4 * decimal_agreement(generated_product, product)
        lower = float(len(lows) == 1 and int(lows[0]) == low)
        upper = decimal_agreement(int(highs[0]), high) if len(highs) == 1 else 0.0
        working = 0.18 * step + 0.11 * lower + 0.10 * upper
        prediction = parse_answer(text)
        if prediction == target:
            scores.append(0.61 + working)
        elif prediction != INVALID:
            scores.append(0.02 + working + 0.18 * decimal_agreement(prediction, target))
        else:
            scores.append(working)
    return scores


def product_step_reward(completions, answer, expression, **kwargs):
    """Reward the generated product in a short-rollout training phase."""
    scores = []
    for completion, question in zip(completions, expression):
        text = completion[0]['content'] if isinstance(completion, list) else completion
        generated = STEP.findall(text)
        product = reductions(question)[0][-1]
        if len(generated) != 1:
            scores.append(0.0)
        elif int(generated[0]) == product:
            scores.append(1.0)
        else:
            scores.append(0.32 * decimal_agreement(int(generated[0]), product))
    return scores


def column_product_reward(completions, answer, expression, **kwargs):
    scores = []
    for completion, target, question in zip(completions, answer, expression):
        hard = PRODUCT_MINUS.fullmatch(question)
        simple = SIMPLE.fullmatch(question)
        if not hard and not (simple and simple[2] == '*'):
            scores.extend(borrow_reward([completion], [target], [question]))
            continue
        text = completion[0]['content'] if isinstance(completion, list) else completion
        target = int(target)
        product = reductions(question)[0][-1] if hard else target
        high, low = divmod(product, 100)
        parts, full = PRODUCT_PARTS.findall(text), FULL_PRODUCT.findall(text)
        work_score = 0.0
        if len(parts) == 1:
            predicted_low, predicted_high = parts[0]
            correct_low = f'{low:02d}'
            work_score += 0.09 * (predicted_low[0] == correct_low[0]) + 0.04 * (predicted_low[1] == correct_low[1])
            work_score += 0.07 * decimal_agreement(int(predicted_high), high)
        if len(full) == 1:
            guess = int(full[0])
            work_score += 0.10 if guess == product else 0.04 * decimal_agreement(guess, product)
        if hard:
            highs, lows = HIGH.findall(text), LOW.findall(text)
            answer_high, answer_low = divmod(target, 100)
            work_score += 0.05 * (len(lows) == 1 and int(lows[0]) == answer_low)
            if len(highs) == 1:
                work_score += 0.05 * decimal_agreement(int(highs[0]), answer_high)
        prediction = parse_answer(text)
        if prediction == target:
            scores.append((0.60 if hard else 0.70) + work_score)
        elif prediction != INVALID:
            scores.append(work_score + 0.18 * decimal_agreement(prediction, target))
        else:
            scores.append(work_score)
    return scores
