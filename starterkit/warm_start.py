"""Train a LoRA warm start from supplied labels and optional model-written context."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.functional import cross_entropy
from transformers import set_seed

from baseline import MODEL_REVISION, load_base, set_adapter_base, trainable_parameters
from reward import PROMPTS, messages, product_trace, reverse_product_trace
from trace_reward import SIMPLE


def read_examples(path, tokenizer, prompt, linked_repeat, verified_prefixes=None):
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    linked = {}
    simple = set()
    sampled = {}
    product_prompts = ('borrow', 'column_product', 'reverse_product')
    uses_linked_steps = prompt in ('first_step', 'partial_products', 'place_values', *product_prompts)
    if uses_linked_steps:
        from linked_labels import first_steps, partial_steps
        linked, simple = (first_steps if prompt in ('first_step', *product_prompts) else partial_steps)(rows)
        print(f'Known working from the provided training rows: {len(simple)} single-operation, '
              f'{len(linked) - len(simple)} multi-operation. Multi-operation examples repeated {linked_repeat} times.')
    if verified_prefixes:
        from linked_labels import load_verified_steps
        kind = 'product' if prompt in product_prompts else 'partial'
        sampled = load_verified_steps(verified_prefixes, rows, kind)
        sampled = {expression: step for expression, step in sampled.items() if expression not in linked}
        print(f'Model-written training prefixes used as conditioning only: {len(sampled)}')
    examples = []
    for row in rows:
        expression = row['expression']
        partial = sampled.get(expression)
        if uses_linked_steps and expression not in linked and partial is None:
            continue
        conversation = messages(expression, prompt)
        if partial is not None:
            if prompt == 'column_product':
                conversation[-1]['content'] = product_trace(partial)
            elif prompt == 'reverse_product':
                conversation[-1]['content'] = reverse_product_trace(partial)
            else:
                conversation[-1]['content'] = f'STEP: {partial}'
        continuation = conversation[-1]['role'] == 'assistant'
        prompt_ids = tokenizer.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=not continuation,
            continue_final_message=continuation,
        )
        answer = str(int(row['answer']))
        target = f'FINAL: {answer}{tokenizer.eos_token}'
        if prompt == 'digit_slots':
            digits = ' '.join(answer.lstrip('-')[::-1])
            sign = '- ' if answer.startswith('-') else ''
            target = f'DIGITS: {sign}{digits}\n{target}'
        if uses_linked_steps:
            step = linked.get(expression)
            simple_subtraction = False
            if prompt in product_prompts:
                match = SIMPLE.fullmatch(expression)
                simple_subtraction = bool(match and match[2] == '-')
                if simple_subtraction:
                    step = match[1]
                if prompt == 'column_product' and match and match[2] == '*':
                    step = product_trace(answer).removeprefix('STEP: ')
                if prompt == 'reverse_product':
                    if match and match[2] == '*':
                        step = reverse_product_trace(answer).removeprefix('STEP: [')
                    else:
                        step = f'{step}]'
            if prompt == 'place_values' and (partial is not None or linked[expression].startswith(('R ', 'L '))):
                target = f'TAIL: {answer[-1]}\nFRONT: {answer[:-1] or "0"}\n{target}'
            if prompt in product_prompts and (partial is not None or simple_subtraction):
                target = f'LOW: {answer[-2:].zfill(2)}\nHIGH: {answer[:-2] or "0"}\n{target}'
            space = '' if prompt == 'reverse_product' else ' '
            target = f'\n{target}' if partial is not None else f'{space}{step}\n{target}'
        answer_ids = tokenizer(target, add_special_tokens=False).input_ids
        repeat = linked_repeat if uses_linked_steps and expression not in simple else 1
        examples.extend([(prompt_ids, answer_ids)] * repeat)
    return examples


def make_batch(examples, pad_id):
    width = max(len(prompt) + len(answer) for prompt, answer in examples)
    first_prediction = min(len(prompt) for prompt, _ in examples) - 1
    inputs, masks, labels = [], [], []
    for prompt, answer in examples:
        padding = width - len(prompt) - len(answer)
        inputs.append(prompt + answer + [pad_id] * padding)
        masks.append([1] * (len(prompt) + len(answer)) + [0] * padding)
        labels.append([-100] * (len(prompt) - first_prediction - 1) + answer + [-100] * padding)
    return (
        torch.tensor(inputs, device='cuda'),
        torch.tensor(masks, device='cuda'),
        torch.tensor(labels, device='cuda'),
        torch.arange(first_prediction, width - 1, device='cuda'),
    )


def train(args):
    set_seed(args.seed)
    base, tokenizer, bf16 = load_base()
    target_modules = ['q_proj', 'v_proj']
    rank_pattern = {}
    alpha_pattern = {}
    if args.layout == 'attention-down':
        target_modules.append('down_proj')
        rank_pattern['down_proj'] = 3
        alpha_pattern['down_proj'] = 6
    if args.init_adapter:
        model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(
            task_type='CAUSAL_LM', r=args.rank, lora_alpha=2 * args.rank,
            target_modules=target_modules, rank_pattern=rank_pattern, alpha_pattern=alpha_pattern,
            lora_dropout=0.0, bias='none',
        ))
    set_adapter_base(model)
    count = trainable_parameters(model)
    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=not bf16)
    examples = read_examples(args.data, tokenizer, args.prompt, args.linked_repeat, args.verified_prefixes)
    if not examples:
        raise ValueError('The training file has no examples')
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    step = 0
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(examples)
        loss_total = torch.zeros((), device='cuda')
        pending = 0
        for offset in range(0, len(examples), args.batch):
            inputs, masks, labels, positions = make_batch(examples[offset:offset + args.batch], tokenizer.pad_token_id)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=dtype):
                logits = model(
                    input_ids=inputs, attention_mask=masks, use_cache=False, logits_to_keep=positions,
                ).logits
                loss = cross_entropy(logits.flatten(0, 1), labels.flatten())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            loss_total += loss.detach()
            pending += 1
            if pending == 10 or offset + args.batch >= len(examples):
                metrics = {'epoch': epoch, 'step': step, 'loss': loss_total.item() / pending}
                history.append(metrics)
                print(metrics, flush=True)
                loss_total.zero_()
                pending = 0

        if args.save_epochs is None or epoch in args.save_epochs or epoch == args.epochs:
            checkpoint = args.output / f'epoch-{epoch}'
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
        history[-1]['seconds'] = time.monotonic() - start
        (args.output / 'history.json').write_text(json.dumps(history, indent=2))

    stats = {
        'trainable_parameters': count, 'seconds': time.monotonic() - start,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'gpu': torch.cuda.get_device_name(), 'base_revision': MODEL_REVISION,
        'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('train.csv'))
    parser.add_argument('--output', type=Path, default=Path('warm-start'))
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--save-epochs', type=int, nargs='+')
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--rank', type=int, default=14)
    parser.add_argument('--layout', choices=('attention', 'attention-down'), default='attention')
    parser.add_argument('--init-adapter', type=Path)
    parser.add_argument('--linked-repeat', type=int, default=1)
    parser.add_argument('--verified-prefixes', type=Path)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--prompt', choices=tuple(name for name in PROMPTS if name != 'equations'), default='direct')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.linked_repeat < 1:
        parser.error('--epochs, --batch, and --linked-repeat must be positive')
    if args.save_epochs and any(not 1 <= epoch <= args.epochs for epoch in args.save_epochs):
        parser.error('--save-epochs must be between 1 and --epochs')
    if args.verified_prefixes and args.prompt not in ('place_values', 'borrow', 'column_product', 'reverse_product'):
        parser.error('--verified-prefixes requires a prompt that supports training prefixes')
    train(args)
