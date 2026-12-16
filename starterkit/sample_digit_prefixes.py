"""Retain right-to-left digit prefixes sampled on the provided training split."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import set_seed

from baseline import load_base
from digit_curriculum import expected_digit
from digit_policy import batch_inputs
from linked_labels import load_verified_steps
from reward import messages
from trace_reward import PRODUCT_MINUS


def collect(args):
    set_seed(args.seed)
    with args.data.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(not row.get('answer') for row in rows):
        raise ValueError('Expected labeled training rows')
    verified = load_verified_steps(args.prior, rows, 'product')
    labels = {row['expression']: row['answer'] for row in rows if PRODUCT_MINUS.fullmatch(row['expression'])}
    prefixes = {expression: '' for expression in labels if expression not in verified}
    model, tokenizer, _ = load_base()
    model = PeftModel.from_pretrained(model, str(args.adapter)).eval()
    encoded = {digit: tokenizer(digit, add_special_tokens=False).input_ids for digit in '0123456789'}
    if any(len(tokens) != 1 for tokens in encoded.values()):
        raise ValueError('The prefix sampler requires single-token digits')
    digit_ids = {digit: tokens[0] for digit, tokens in encoded.items()}
    actions = torch.tensor(list(digit_ids.values()), device='cuda')
    for position in range(4):
        eligible = [expression for expression, prefix in prefixes.items() if len(prefix) == position]
        for start in range(0, len(eligible), args.batch):
            batch = eligible[start:start + args.batch]
            prompts = []
            for expression in batch:
                conversation = messages(expression, 'reverse_product')
                conversation[-1]['content'] += prefixes[expression]
                ids = tokenizer.apply_chat_template(conversation, continue_final_message=True, tokenize=True)
                correct_id = digit_ids[expected_digit(labels[expression], expression, position)]
                prompts.append((ids, correct_id))
            inputs, expected = batch_inputs(prompts, tokenizer.pad_token_id)
            with torch.inference_mode():
                logits = model(**inputs).logits[:, -1, actions].float()
                sampled = torch.multinomial(torch.softmax(logits / args.temperature, dim=-1), args.samples, replacement=True)
                proposals = actions[sampled]
            matching = proposals == expected[:, None]
            for expression, sampled, mask in zip(batch, proposals.cpu().tolist(), matching.cpu().tolist()):
                selected = next((token for token, match in zip(sampled, mask) if match), None)
                if selected is not None:
                    prefixes[expression] += tokenizer.decode([selected])
        print(f'After digit {position + 1}: {dict(Counter(map(len, prefixes.values())))}', flush=True)
    retained = {expression: prefix for expression, prefix in prefixes.items() if prefix}
    args.output.write_text(json.dumps(retained, indent=2), encoding='utf-8')
    verified.update({expression: prefix[::-1].lstrip('0') or '0' for expression, prefix in retained.items() if len(prefix) == 4})
    args.products.write_text(json.dumps(verified, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--products', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=64)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--temperature', type=float, default=1.45)
    parser.add_argument('--seed', type=int, default=43)
    collect(parser.parse_args())
