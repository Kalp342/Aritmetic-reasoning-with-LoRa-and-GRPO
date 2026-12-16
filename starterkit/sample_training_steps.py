"""Sample and verify model-written products on the supplied training questions."""

import argparse
import csv
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import set_seed

from baseline import load_base
from linked_labels import load_verified_steps, partial_steps
from reward import messages
from trace_reward import PARTIAL, PRODUCT_MINUS, STEP, partial_fraction, reductions


def collect(args):
    set_seed(args.seed)
    with args.data.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(not row.get('answer') for row in rows):
        raise ValueError('Expected labeled training rows')
    linked = partial_steps(rows)[0] if args.kind == 'partial' else {}
    verified = load_verified_steps(args.prior, rows, args.kind) if args.prior else {}
    expressions = [
        row['expression'] for row in rows
        if PRODUCT_MINUS.fullmatch(row['expression']) and row['expression'] not in linked
        and row['expression'] not in verified
    ]
    model, tokenizer, _ = load_base()
    model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    for offset in range(0, len(expressions), args.batch):
        batch = expressions[offset:offset + args.batch]
        prompts = [tokenizer.apply_chat_template(
            messages(expression, 'partial_products' if args.kind == 'partial' else args.source_prompt),
            tokenize=False, continue_final_message=True,
        ) for expression in batch]
        tokens = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            sampled = model.generate(
                **tokens, do_sample=True, num_return_sequences=args.samples, max_new_tokens=16,
                temperature=args.temperature, top_p=1.0, top_k=0, pad_token_id=tokenizer.pad_token_id,
            )
        outputs = tokenizer.batch_decode(sampled[:, tokens['input_ids'].shape[1]:], skip_special_tokens=True)
        for index, expression in enumerate(batch):
            reduction = reductions(expression)
            group = outputs[index * args.samples:(index + 1) * args.samples]
            for completion in group:
                text = 'STEP:' + completion
                if args.kind == 'partial' and partial_fraction(text, reduction) == 1.0:
                    match = PARTIAL.search(text)
                    verified[expression] = ' '.join(match.groups()).upper()
                    break
                if args.kind == 'product':
                    matches = STEP.findall(text)
                    if len(matches) == 1 and int(matches[0]) == reduction[0][-1]:
                        verified[expression] = matches[0]
                        break
        print(f'Scanned {offset + len(batch)}/{len(expressions)} training expressions, verified {len(verified)}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(verified, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--samples', type=int, default=8)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--kind', choices=('partial', 'product'), default='partial')
    parser.add_argument('--source-prompt', choices=('first_step', 'borrow'), default='first_step')
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    collect(parser.parse_args())
