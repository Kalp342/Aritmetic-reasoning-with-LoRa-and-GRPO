"""Build and score original training questions at individual product-digit positions."""

import json
import re

from reward import INVALID, messages, parse_answer
from trace_reward import FULL_PRODUCT, PRODUCT_MINUS, SIMPLE, STEP, borrow_reward, decimal_agreement, reductions


COMPLETED = re.compile(r'^[ \t]*STEP:[ \t]*\[([0-9]{4})\][ \t]*$', re.MULTILINE | re.IGNORECASE)
STEP_BRACKETS = re.compile(r'^[ \t]*STEP:[ \t]*\[([+-]?[0-9]+)\][ \t]*$', re.MULTILINE | re.IGNORECASE)


def reversed_digits(product):
    return str(product).zfill(4)[::-1]


def multiplication_types(expression):
    simple = SIMPLE.fullmatch(expression)
    return bool(PRODUCT_MINUS.fullmatch(expression)), bool(simple and simple[2] == '*')


def expected_digit(label, question, position, canonical=False):
    product = reductions(question)[0][-1] if PRODUCT_MINUS.fullmatch(question) else int(label)
    digits = str(product) if canonical else reversed_digits(product)
    return digits[position]


def load_partial_digit_prefixes(path, rows):
    provided = {row['expression']: row['answer'] for row in rows}
    sampled = json.loads(path.read_text(encoding='utf-8'))
    for expression, prefix in sampled.items():
        if expression not in provided or not PRODUCT_MINUS.fullmatch(expression) or not re.fullmatch(r'[0-9]{1,4}', prefix):
            raise ValueError(f'Invalid sampled digit prefix for {expression!r}')
        target = reversed_digits(reductions(expression)[0][-1])
        if not target.startswith(prefix):
            raise ValueError(f'Incorrect sampled digit prefix for {expression!r}')
    return sampled


def build_digit_examples(rows, verified, partial=None, prompt_name='reverse_product'):
    partial = partial or {}
    canonical = prompt_name == 'borrow'
    examples = []
    for row in rows:
        question = row['expression']
        hard, simple = multiplication_types(question)
        if not hard and not simple:
            continue
        known = row['answer'] if simple else verified.get(question)
        if canonical:
            digits = str(known) if known is not None else ''
            positions = range(max(1, len(digits)))
        else:
            digits = reversed_digits(known) if known is not None else partial.get(question, '')
            positions = range(min(4, len(digits) + 1))
        for position in positions:
            prompt = messages(question, prompt_name)
            if canonical:
                if position:
                    prompt[-1]['content'] += ' ' + digits[:position]
            else:
                prompt[-1]['content'] += digits[:position]
            example = {
                'prompt': prompt, 'answer': int(row['answer']), 'expression': question, 'digit_position': position,
                'canonical': canonical, 'after_space': canonical and position == 0,
            }
            repeats = 2 if hard and position in (1, 2) else 1
            examples.extend([example] * repeats)
    return examples


def reverse_product_reward(completions, answer, expression, **kwargs):
    scores = []
    for completion, label, question in zip(completions, answer, expression):
        text = completion[0]['content'] if isinstance(completion, list) else completion
        hard, simple = multiplication_types(question)
        if not hard and not simple:
            plain = STEP_BRACKETS.sub(r'STEP: \1', text)
            scores.extend(borrow_reward([plain], [label], [question]))
            continue
        label = int(label)
        product = reductions(question)[0][-1] if hard else label
        digits = COMPLETED.findall(text)
        weights = (0.12, 0.34, 0.34, 0.20)
        digit_score = sum(weight for weight, a, b in zip(weights, digits[0], reversed_digits(product)) if a == b) if len(digits) == 1 else 0.0
        written = FULL_PRODUCT.findall(text)
        if hard:
            plain = STEP_BRACKETS.sub(f'STEP: {written[0]}' if len(written) == 1 else '', text)
            terminal = borrow_reward([plain], [label], [question])[0]
            scores.append(0.85 * terminal + 0.15 * digit_score)
        else:
            completed_product = float(len(written) == 1 and int(written[0]) == product)
            prediction = parse_answer(text)
            final_score = 0.75 if prediction == label else 0.0
            if prediction != INVALID and prediction != label:
                final_score = 0.18 * decimal_agreement(prediction, label)
            scores.append(final_score + 0.17 * digit_score + 0.08 * completed_product)
    return scores


def borrow_interleaved_reward(completions, answer, expression, prefix_length, **kwargs):
    """Keep the final-answer objective while rewarding the next digit after a verified prefix."""
    terminal = borrow_reward(completions, answer, expression)
    scores = []
    for completion, label, question, position, reward in zip(completions, answer, expression, prefix_length, terminal):
        if position < 0:
            scores.append(reward)
            continue
        text = completion[0]['content'] if isinstance(completion, list) else completion
        products = STEP.findall(text)
        next_correct = float(len(products) == 1 and len(products[0]) > position
                             and products[0][position] == expected_digit(label, question, position, canonical=True))
        if parse_answer(text) == int(label):
            scores.append(0.75 + 0.25 * next_correct)
        else:
            scores.append(0.57 * reward + 0.35 * next_correct)
    return scores
