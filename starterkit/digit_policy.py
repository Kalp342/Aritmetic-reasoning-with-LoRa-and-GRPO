"""Single-token GRPO with one model forward pass per distinct prompt."""

import json
from pathlib import Path
import random
import time

import torch
from transformers import get_linear_schedule_with_warmup

from digit_curriculum import expected_digit


def prepare_examples(examples, tokenizer, prompt_limit):
    digit_tokens = [tokenizer(str(digit), add_special_tokens=False).input_ids for digit in range(10)]
    if any(len(tokens) != 1 for tokens in digit_tokens) or len({tokens[0] for tokens in digit_tokens}) != 10:
        raise ValueError('The product-digit curriculum requires ten distinct single-token digits')
    token_ids = [tokens[0] for tokens in digit_tokens]
    space = tokenizer(' ', add_special_tokens=False).input_ids
    prepared = []
    for row in examples:
        prompt = tokenizer.apply_chat_template(row['prompt'], continue_final_message=True, tokenize=True)
        if row['after_space']:
            prompt += space
        digit = expected_digit(row['answer'], row['expression'], row['digit_position'], row['canonical'])
        prepared.append((prompt[-prompt_limit:], token_ids[int(digit)]))
    return prepared, torch.tensor(token_ids, device='cuda')


def batches(examples, micro_batch, seed):
    rng = random.Random(seed)
    order = list(range(len(examples)))
    while True:
        rng.shuffle(order)
        for start in range(0, len(order), micro_batch):
            yield [examples[index] for index in order[start:start + micro_batch]]


def batch_inputs(rows, pad_token):
    sequences = [row[0] for row in rows]
    width = max(map(len, sequences))
    padded = [[pad_token] * (width - len(ids)) + ids for ids in sequences]
    masks = [[0] * (width - len(ids)) + [1] * len(ids) for ids in sequences]
    attention_mask = torch.tensor(masks, device='cuda')
    index = attention_mask.cumsum(-1) - 1
    return {
        'input_ids': torch.tensor(padded, device='cuda'), 'attention_mask': attention_mask,
        'position_ids': index.clamp_min(0), 'use_cache': False, 'logits_to_keep': 1,
    }, torch.tensor([row[1] for row in rows], device='cuda')


def initial_digit_reference(model, examples, digit_ids, tokenizer, batch_size, dtype):
    model.eval()
    prepared = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        inputs, _ = batch_inputs(batch, tokenizer.pad_token_id)
        with torch.no_grad(), torch.autocast('cuda', dtype=dtype):
            logits = model(**inputs).logits[:, -1, digit_ids].float().cpu()
        prepared.extend((row[0], row[1], distribution) for row, distribution in zip(batch, logits))
    return prepared


def group_loss(model, inputs, expected, digit_ids, args, dtype, initial_ref=None):
    with torch.autocast('cuda', dtype=dtype):
        logits = model(**inputs).logits[:, -1]
    temperature = args.temperature
    if args.digit_logit_span is not None:
        digit_logits = logits.detach().float()[:, digit_ids]
        spread = digit_logits.amax(dim=-1, keepdim=True) - digit_logits.amin(dim=-1, keepdim=True)
        temperature = (spread / args.digit_logit_span).clamp_min(args.temperature)
    scaled = logits.float() / temperature
    if args.digit_actions_only:
        numeric = scaled[:, digit_ids]
        log_probs = torch.log_softmax(numeric, dim=-1)
        syntax_loss = torch.logsumexp(scaled, dim=-1) - torch.logsumexp(numeric, dim=-1)
    else:
        log_probs = torch.log_softmax(scaled, dim=-1)
        syntax_loss = None
    actions = torch.multinomial(log_probs.detach().exp(), args.group_size, replacement=True)
    action_log_probs = log_probs.gather(-1, actions)
    tokens = digit_ids[actions] if args.digit_actions_only else actions
    correct = tokens == expected[:, None]
    rewards = torch.where(correct, 1.0, 0.05 * torch.isin(tokens, digit_ids))
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True)
    advantage = centered / (std + 1e-4)
    ratio = torch.exp(action_log_probs - action_log_probs.detach())
    loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
    if args.beta:
        if initial_ref is None:
            with torch.no_grad(), model.disable_adapter(), torch.autocast('cuda', dtype=dtype):
                ref = model(**inputs).logits[:, -1].float()
                if args.digit_actions_only:
                    ref = ref[:, digit_ids]
        else:
            ref = initial_ref
        reference = torch.log_softmax(ref / temperature, dim=-1).gather(-1, actions)
        delta = reference - action_log_probs
        loss = loss + args.beta * (delta.exp() - delta - 1)
    loss = loss.mean()
    if syntax_loss is not None:
        loss = loss + 0.05 * syntax_loss.mean()
    return loss, torch.stack((rewards.mean(), correct.float().mean(), (std == 0).float().mean()))


def train(model, tokenizer, bf16, args, examples, parameter_count, revision):
    if args.completion_tokens != 1 or args.group_size < 2:
        raise ValueError('Single-token GRPO requires a one-token limit and groups of at least two')
    if not examples:
        raise ValueError('No multiplication training contexts')
    prepared, digit_ids = prepare_examples(examples, tokenizer, args.prompt_tokens)
    dtype = torch.bfloat16 if bf16 else torch.float16
    use_initial = args.digit_reference == 'initial' and bool(args.beta)
    if use_initial:
        prepared = initial_digit_reference(model, prepared, digit_ids, tokenizer, args.micro_batch, dtype)
        print('Cached the initial adapter’s digit policy for the KL reference.', flush=True)
    training_batches = batches(prepared, args.micro_batch, args.seed)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    parameters = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    schedule = get_linear_schedule_with_warmup(optimizer, 0, args.steps)
    scaler = torch.amp.GradScaler('cuda', enabled=not bf16)
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    started = time.monotonic()
    accumulated = torch.zeros(3, device='cuda')
    batches_since_log = 0
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            rows = next(training_batches)
            inputs, expected = batch_inputs(rows, tokenizer.pad_token_id)
            ref = torch.stack([row[2] for row in rows]).to('cuda') if use_initial else None
            loss, metrics = group_loss(model, inputs, expected, digit_ids, args, dtype, ref)
            scaler.scale(loss / args.grad_accum).backward()
            accumulated += metrics.detach()
            batches_since_log += 1
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if step % 10 == 0 or step == args.steps:
            reward, exact, flat = (accumulated / batches_since_log).tolist()
            record = {'step': step, 'reward': reward, 'sampled_digit_accuracy': exact,
                      'frac_reward_zero_std': flat, 'seconds': time.monotonic() - started}
            history.append(record)
            print(record, flush=True)
            accumulated.zero_()
            batches_since_log = 0
        if args.save_steps and step % args.save_steps == 0:
            model.save_pretrained(args.output / f'checkpoint-{step}')
    model.save_pretrained(args.output / 'adapter')
    tokenizer.save_pretrained(args.output / 'adapter')
    (args.output / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    stats = {'trainable_parameters': parameter_count, 'seconds': time.monotonic() - started,
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30, 'gpu': torch.cuda.get_device_name(),
             'base_revision': revision, 'contexts': len(prepared),
             'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}
    (args.output / 'stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(stats, flush=True)
