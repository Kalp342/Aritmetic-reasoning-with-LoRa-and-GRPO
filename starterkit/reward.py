"""Shared answer parser and GRPO reward; no GPU dependencies."""
import re
INVALID = -999999

def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))

def arithmetic_reward(completions, answer, **kwargs):
    # Conversational TRL datasets yield list-of-message completions.
    texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
    return [1.0 if parse_answer(t) == int(a) else
            0.1 if parse_answer(t) != INVALID else 0.0
            for t,a in zip(texts,answer)]

def distance_reward(completions, answer, **kwargs):
    """Give bounded partial credit to numerically closer valid answers during training."""
    rewards = []
    for completion, target in zip(completions, answer):
        text = completion[0]['content'] if isinstance(completion, list) else completion
        prediction = parse_answer(text)
        target = int(target)
        if prediction == INVALID:
            rewards.append(0.0)
        elif prediction == target:
            rewards.append(1.0)
        else:
            relative_error = abs(prediction - target) / max(10, abs(target))
            rewards.append(0.1 + 0.25 / (1.0 + 10.0 * relative_error))
    return rewards

def digit_reward(completions, answer, **kwargs):
    """Award partial credit for correct decimal places in training answers."""
    rewards = []
    for completion, label in zip(completions, answer):
        text = completion[0]['content'] if isinstance(completion, list) else completion
        prediction = parse_answer(text)
        target = int(label)
        if prediction == INVALID:
            rewards.append(0.0)
        elif prediction == target:
            rewards.append(1.0)
        else:
            predicted_digits = str(abs(prediction))[::-1]
            target_digits = str(abs(target))[::-1]
            match = sum(left == right for left, right in zip(predicted_digits, target_digits))
            fraction = match / max(len(predicted_digits), len(target_digits))
            relative_error = abs(prediction - target) / max(10, abs(target))
            rewards.append(0.08 + 0.22 * fraction + 0.10 / (1.0 + 10.0 * relative_error))
    return rewards

PROMPTS = {
    'schoolbook': (
        'Calculate {expression}. Show compact equations, one per line. Multiply by columns, '
        'ones first. Write the ones product, the two cross products and their sum for two-digit '
        'factors, add the carry, then form the high part. Write P= with the product. For product '
        'minus a term, subtract from its low two digits with borrowing, then adjust its high part. '
        'Finish with FINAL: and the integer.'
    ),
    'starter': (
        'Calculate {expression}. Use standard order of operations. Show brief working if helpful. '
        'End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'
    ),
    'worked': (
        'Calculate {expression}. Show brief working, one operation per line. Evaluate brackets '
        'first, then multiplication, then addition or subtraction. End with a separate line '
        'FINAL: followed by the integer answer.'
    ),
    'decompose': (
        'Solve {expression}. Show the intermediate values. For a two-digit multiplier, split it '
        'into tens and ones, compute the two partial products, then add them. Compute parentheses '
        'before multiplying, and finish any remaining addition or subtraction last. End with a '
        'separate line containing only FINAL: and the integer answer.'
    ),
    'direct': (
        'Calculate {expression} using the standard order of operations. Answer with one line '
        'containing FINAL: followed by the integer answer.'
    ),
    'short_work': (
        'Calculate {expression}. For an expression with multiple operations, write one short line '
        'for each operation, starting with the innermost parentheses or the multiplication. '
        'For a single operation, give the answer directly. Your last line must use this exact '
        'format: FINAL: 42. Replace 42 with the answer.'
    ),
    'equations': (
        'Solve {expression}. Write one equation per line, using digits and +, -, or *. '
        'Work from the innermost parentheses, then multiplication, then addition or subtraction. '
        'For two two-digit factors, split one factor into tens and ones and show both partial '
        'products and their sum. Finish with a line exactly like FINAL: 42, with your answer in place of 42.'
    ),
    'reduction': (
        'Calculate {expression}. If there are two operations, do the operation in parentheses first, '
        'or the multiplication first if there are no parentheses. Write that intermediate number on '
        'its own line as STEP: <integer>. Then do the remaining operation. Finish with a separate '
        'line in the format FINAL: 42, replacing 42 with the answer.'
    ),
    'digit_slots': (
        'Calculate {expression}. The same expression with each operand split into digits, ones '
        'place first, is {digit_view}. Use standard precedence. On a line starting DIGITS: write '
        'the answer digits in ones-first order, separated by spaces. On the next line write '
        'FINAL: followed by the ordinary integer answer.'
    ),
    'step_demo': (
        'Calculate {expression}. If it has two operations, write the result of the first operation '
        'on one STEP: line. Use standard precedence. End with one FINAL: line giving only the integer answer.'
    ),
    'first_step': (
        'Calculate {expression}. Use standard precedence. Write the integer result of the first '
        'operation on the STEP: line, then finish with the answer on a separate FINAL: line. '
        'For a one-operation expression the two values are the same. Use only an integer after each label.'
    ),
    'partial_products': (
        'Calculate {expression}. Use standard precedence. Write the first operation result on the STEP: line. '
        'For a product of two two-digit numbers, split one factor. Write R if you split the right factor '
        'or L if you split the left, then the products of the other factor with its tens digit and ones digit, '
        'in that order. Combine the tens product times ten and the ones product, then apply the remaining '
        'operation. End on a separate FINAL: line with the integer answer.'
    ),
    'place_values': (
        'Calculate {expression} in standard order. Normally write the first operation result on STEP: '
        'and the answer on FINAL:. For two two-digit factors followed by subtraction, use STEP: R P Q '
        'if you split the right factor, or STEP: L P Q if you split the left. P is the other factor times '
        'the tens digit. Q is the other factor times the ones digit. Subtract the last term from Q. '
        'Write TAIL: with the ones digit of that difference, between 0 and 9. The place value to its left '
        'is P plus the difference divided by 10 and rounded down. Write it on FRONT:. End with '
        'FINAL: followed by the full integer, joining FRONT and TAIL.'
    ),
    'borrow': (
        'Calculate {expression}. For a subtraction alone, write the first operand on STEP:. '
        'For multiplication of two two-digit factors followed by subtraction, write the product '
        'on STEP:. In either case subtract the last term from the last two digits of STEP. If needed, '
        'borrow 100 and decrease the digits to the left by one. Write the resulting last two digits '
        'on LOW: and the remaining digits on HIGH:. End with the complete integer answer on FINAL:. '
        'For other expressions, put the first operation result on STEP: and the answer on FINAL:.'
    ),
    'column_product': (
        'Calculate {expression}. For a multiplication alone or a multiplication followed by subtraction, '
        'work out the product from right to left. Start with the ones digits multiplied together. '
        'Carry its tens into the sum of the two cross products to get the tens digit. '
        'Carry again into the product of the tens digits. A one-digit factor has a zero tens digit. '
        'On STEP:, write the last two product digits, then a space and the digits above them. '
        'On PRODUCT:, write the full product. If subtraction remains, subtract from the product’s last '
        'two digits, borrowing 100 and decreasing the higher part when needed. Give those parts on LOW: '
        'and HIGH:, then give the full answer on FINAL:. For a subtraction alone use the same LOW and HIGH '
        'procedure, with just the first operand on STEP:. For other expressions use just the first '
        'operation result on STEP: and the complete answer on FINAL:.'
    ),
    'reverse_product': (
        'Calculate {expression}. For a multiplication alone or a multiplication followed by subtraction, '
        'write four product digits from ones to thousands inside STEP brackets, using zero for unused places. '
        'For each place, include the carry from the previous place. The ones column multiplies the ones '
        'digits. The tens column adds the two cross products and the carry. The higher columns multiply '
        'the tens digits and add the remaining carry. Write the usual integer on PRODUCT:. If subtraction '
        'remains, subtract from the last two digits, borrowing from the rest when needed. Write the last '
        'two digits on LOW: and the rest on HIGH:. For subtraction alone put its first operand inside STEP '
        'brackets and use LOW and HIGH. In all other cases put the first operation result inside STEP brackets. '
        'End with FINAL: and the complete integer answer.'
    ),
}

def product_trace(digits):
    """Format an existing product string for a training prefix or target."""
    return f'STEP: {digits[-2:].zfill(2)} {digits[:-2] or "0"}\nPRODUCT: {digits}'

def reverse_product_trace(digits):
    return f'STEP: [{digits.zfill(4)[::-1]}]\nPRODUCT: {digits}'

def messages(expression, prompt='starter'):
    if prompt == 'schoolbook_digits':
        return [{'role': 'user', 'content': (
            'Calculate in columns, ones first. Write each digit multiplication and carry as an equation, '
            'then P= for the assembled product. For a final subtraction use its low and high parts. '
            'Finish with FINAL: and the integer. The operands in tens|ones notation are '
            + re.sub(r'\d+', lambda m: '|'.join(m[0].zfill(2)), expression)
            + '. Expression: ' + expression)}]
    fields = {'expression': expression}
    if prompt == 'digit_slots':
        fields['digit_view'] = re.sub(
            r'[0-9]+', lambda match: '[' + ' '.join(match[0].zfill(2)[::-1]) + ']', expression,
        )
    conversation = []
    if prompt == 'step_demo':
        # All values in these two fixed examples are labels in the provided training CSV.
        conversation.extend([
            {'role': 'user', 'content': 'Calculate 69 + 92.'},
            {'role': 'assistant', 'content': 'FINAL: 161'},
            {'role': 'user', 'content': 'Calculate (84 - 23) * 6.'},
            {'role': 'assistant', 'content': 'STEP: 61\nFINAL: 366'},
        ])
    if prompt in ('partial_products', 'place_values'):
        # The final answer and both partial products are labels in the training CSV.
        working = 'STEP: R 208 156\n'
        if prompt == 'place_values':
            working += 'TAIL: 4\nFRONT: 220\n'
        conversation.extend([
            {'role': 'user', 'content': 'Calculate 26 * 86 - 32.'},
            {'role': 'assistant', 'content': working + 'FINAL: 2204'},
        ])
        if prompt == 'place_values':
            conversation.extend([
                {'role': 'user', 'content': 'Calculate 17 * 73 - 73.'},
                {'role': 'assistant', 'content': 'STEP: R 119 51\nTAIL: 8\nFRONT: 116\nFINAL: 1168'},
            ])
    conversation.append({'role': 'user', 'content': PROMPTS[prompt].format(**fields)})
    if prompt == 'reverse_product':
        conversation.append({'role': 'assistant', 'content': 'STEP: ['})
    elif prompt in ('equations', 'first_step', 'partial_products', 'place_values', 'borrow', 'column_product'):
        conversation.append({'role': 'assistant', 'content': 'Work:' if prompt == 'equations' else 'STEP:'})
    return conversation

PROMPTS['schoolbook_digits'] = PROMPTS['schoolbook']

if __name__=='__main__':
    assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    assert parse_answer('FINAL: -12') == -12
    for text in ('7','FINAL: 7\nFINAL: 8','FINAL: 7.0','FINAL: 7\nextra',''):
        assert parse_answer(text)==INVALID
    assert arithmetic_reward(['FINAL: 7','FINAL: 8','7'],[7,7,7])==[1.0,0.1,0.0]
    print('Parser and reward tests passed.')
