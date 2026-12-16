"""Process-reward GRPO on the original training expressions, with verified on-policy roll-ins."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import set_seed

from baseline import MODEL_REVISION, load_base, set_adapter_base, trainable_parameters
from reward import messages, parse_answer
from trace_reward import reductions


def reference_tokens(row, tokenizer, fixed_borrow=False):
    """Training reward only. Each action is checked against a column of this training question."""
    lines = []
    operations = reductions(row['expression'])
    for index, (a, op, b, result) in enumerate(operations):
        if op == '*' and a >= 10:
            at, au = divmod(a, 10)
            bt, bu = divmod(b, 10)
            low = au * bu
            cross = at * bu
            lines.extend([f'{au}*{bu}={low}', f'{at}*{bu}={cross}'])
            if b >= 10:
                other = au * bt
                lines.extend([f'{au}*{bt}={other}', f'{cross}+{other}={cross + other}'])
                cross += other
            middle = cross + low // 10
            lines.append(f'{cross}+{low // 10}={middle}')
            if b >= 10:
                high = at * bt
                lines.extend([f'{at}*{bt}={high}', f'{high}+{middle // 10}={high + middle // 10}'])
            lines.append(f'P={result}')
        elif op == '-' and index and operations[0][1] == '*':
            high, low = divmod(a, 100)
            if fixed_borrow:
                buffer = low + 100 - b
                lines.extend([f'{100+low}-{b}={buffer:03d}', f'{high}-1={high-1}',
                              f'{high-1}+{buffer//100}={high-1+buffer//100}'])
                continue
            borrow = int(low < b)
            low += 100 * borrow
            lines.extend([f'{low}-{b}={low - b}', f'{high}-{borrow}={high - borrow}'])
        else:
            lines.append(f'{a}{op}{b}={result}')
    text = '\n'.join([*lines, f'FINAL: {row["answer"]}'])
    if operations[-1][-1] != int(row['answer']) or parse_answer(text) != int(row['answer']):
        raise ValueError(f'Inconsistent training label {row["id"]}')
    tokens = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(tokens) > 128:
        raise ValueError('Training trace exceeds inference budget')
    return tokens


def load_fit(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    with (Path(__file__).parent / 'train.csv').open(newline='') as f:
        provided = {r['id']: r for r in csv.DictReader(f)}
    if not rows or any(provided.get(row['id']) != row for row in rows):
        raise ValueError('The process verifier accepts original training rows only')
    return rows


def action_vocabulary(tok):
    pieces = ['0123456789', '*', '+', '-', '=', '\n', 'P=', 'FINAL: ', ' ', ':']
    ids = {tok.eos_token_id}
    for piece in pieces:
        ids.update(tok.encode(piece, add_special_tokens=False))
    return torch.tensor(sorted(ids), device='cuda')


def behavior(logits, temperature, exploration):
    prob = (logits.float() / temperature).softmax(-1)
    return (1 - exploration) * prob + exploration / prob.shape[-1]


@torch.no_grad()
def collect(model, tok, rows, args, actions):
    """Advance only with a sampled action accepted by the training verifier."""
    model.eval()
    head = model.get_output_embeddings().weight[actions]
    examples = []
    for start in range(0, len(rows), args.collect_batch):
        batch = rows[start:start + args.collect_batch]
        prompts = [tok.apply_chat_template(messages(r['expression'], args.prompt), tokenize=True,
                                            add_generation_prompt=True) for r in batch]
        targets = [reference_tokens(r, tok, args.fixed_borrow) for r in batch]
        permitted = set(actions.tolist())
        if any(set(t) - permitted for t in targets):
            raise ValueError('Unexpected trace token outside the fixed arithmetic alphabet')
        width = max(map(len, prompts))
        ids = torch.tensor([[tok.pad_token_id] * (width-len(p)) + p for p in prompts], device='cuda')
        mask = torch.tensor([[0] * (width-len(p)) + [1] * len(p) for p in prompts], device='cuda')
        cache = None
        paths = [[] for _ in batch]
        for i in range(max(map(len, targets))):
            positions = mask.cumsum(-1).sub(1).clamp_min(0)[:, -ids.shape[1]:]
            output = model.base_model.model.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                                  past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            probs = behavior(F.linear(output.last_hidden_state[:, -1], head), 1.4, 0.5)
            expected = torch.tensor([t[i] if i < len(t) else tok.eos_token_id for t in targets], device='cuda')
            for attempt in range(10):
                samples = actions[torch.multinomial(probs, 512, replacement=True)]
                reward = samples.eq(expected[:, None])
                if reward.any(-1).all():
                    break
            else:
                raise RuntimeError('No accepted roll-in. Increase the exploration group.')
            ids = samples.gather(1, reward.int().argmax(-1, keepdim=True))
            for path, target, action in zip(paths, targets, ids[:, 0].tolist()):
                if i < len(target):
                    path.append(action)
            mask = F.pad(mask, (0, 1), value=1)
        examples.extend((p, path) for p, path in zip(prompts, paths))
    model.train()
    return examples


def update_loss(model, tok, batch, actions, args):
    """Sample one-token groups along verified roll-ins, averaging over token positions."""
    size = max(len(p) + len(y) - 1 for p, y in batch)
    sequences = [p + y[:-1] for p, y in batch]
    ids = torch.tensor([s + [tok.pad_token_id]*(size-len(s)) for s in sequences], device='cuda')
    mask = torch.tensor([[1]*len(s) + [0]*(size-len(s)) for s in sequences], device='cuda')
    hidden = model.base_model.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    states = torch.cat([h[len(p)-1:len(p)+len(y)-1] for h,(p,y) in zip(hidden,batch)])
    targets = torch.tensor([t for _, path in batch for t in path], device='cuda')
    head = model.get_output_embeddings().weight
    logits = F.linear(states, head[actions])
    temperature = args.temperature
    if args.adaptive:
        temperature = (logits.detach().float().amax(-1, keepdim=True)
                       - logits.detach().float().amin(-1, keepdim=True)).div(8).clamp_min(temperature)
    probs = behavior(logits, temperature, args.exploration)
    sample = torch.multinomial(probs.detach(), args.group, replacement=True)
    rewards = actions[sample].eq(targets[:, None]).float()
    advantage = (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True) + 1e-4)
    logp = probs.gather(-1, sample).log()
    ratio = (logp - logp.detach()).exp()
    token_loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean(-1)
    if args.challenge:
        # Contrast the previously verified roll-in action with the policy's strongest alternative.
        # Both actions are available only during training. Greedy evaluation uses the entire vocabulary.
        verified = targets[:, None].eq(actions)
        rival = logits.detach().masked_fill(verified, -torch.inf).argmax(-1)
        rival_logits = logits.gather(1, rival[:, None]).flatten()
        pair = torch.stack((logits[verified], rival_logits), -1).float()
        gap = (pair[:, 0] - pair[:, 1]).detach()
        pair_temperature = (gap.abs()/2.5).clamp_min(1.0)
        log_pair = (pair/pair_temperature[:, None]).log_softmax(-1)
        draws = torch.multinomial(log_pair.detach().exp(), args.group, replacement=True)
        scores = draws.eq(0).float()
        adv = (scores-scores.mean(-1, keepdim=True))/(scores.std(-1, keepdim=True)+1e-4)
        lp = log_pair.gather(1, draws)
        rr = (lp-lp.detach()).exp()
        pair_loss = -torch.minimum(rr*adv, rr.clamp(0.8,1.2)*adv).mean(-1)
        weight = (gap < 3).float()
        token_loss = token_loss.mean() + (pair_loss*weight).sum()/weight.sum().clamp_min(1)
    # Reserving probability mass for the grammar prevents free decoding from drifting into prose.
    # This term uses exactly the same fixed alphabet at each position and has no answer target.
    ix = torch.randperm(len(states), device='cuda')[:max(1, len(states)//12)]
    full = F.linear(states[ix], head).float().logsumexp(-1)
    grammar = logits[ix].float().logsumexp(-1)
    return token_loss.mean() + 0.15 * (full - grammar).mean(), rewards.mean().detach(), logits.argmax(-1).detach().eq(
        targets[:, None].eq(actions).int().argmax(-1)).float().mean()


def run(args):
    set_seed(args.seed)
    rows = load_fit(args.data)
    base, tok, bf16 = load_base()
    model = PeftModel.from_pretrained(base, str(args.adapter), is_trainable=True)
    set_adapter_base(model)
    count = trainable_parameters(model)
    dtype = torch.bfloat16 if bf16 else torch.float16
    actions = action_vocabulary(tok)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.autocast('cuda', dtype=dtype):
        examples = collect(model, tok, rows, args, actions)
    print(f'Collected {len(examples)} original questions, longest accepted path '
          f'{max(len(y) for _, y in examples)} tokens in {time.monotonic()-start:.1f}s', flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    order = list(range(len(examples)))
    history = []
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(order)
        averages = torch.zeros(2, device='cuda')
        steps = 0
        for offset in range(0, len(order), args.batch):
            batch = [examples[i] for i in order[offset:offset+args.batch]]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=dtype):
                loss, reward, accuracy = update_loss(model, tok, batch, actions, args)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1)
            optimizer.step()
            averages += torch.stack((reward, accuracy))
            steps += 1
        mean_reward, token_accuracy = (averages / steps).tolist()
        history.append(dict(epoch=epoch, reward=mean_reward, token_accuracy=token_accuracy,
                            seconds=time.monotonic()-start))
        print(history[-1], flush=True)
        if epoch in args.save or epoch == args.epochs:
            model.save_pretrained(args.output / f'epoch-{epoch}')
        (args.output/'history.json').write_text(json.dumps(history, indent=2))
    stats = dict(trainable_parameters=count, seconds=time.monotonic()-start, gpu=torch.cuda.get_device_name(),
                 peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, base_revision=MODEL_REVISION,
                 arguments={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()})
    (args.output/'stats.json').write_text(json.dumps(stats, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'output', 'adapter'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--save', nargs='+', type=int, default=[4, 8, 14])
    parser.add_argument('--batch', type=int, default=20)
    parser.add_argument('--collect-batch', type=int, default=48)
    parser.add_argument('--group', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--temperature', type=float, default=1.8)
    parser.add_argument('--exploration', type=float, default=0.12)
    parser.add_argument('--seed', type=int, default=46)
    parser.add_argument('--prompt', choices=('schoolbook','schoolbook_digits'), default='schoolbook')
    parser.add_argument('--adaptive', action='store_true')
    parser.add_argument('--challenge', action='store_true')
    parser.add_argument('--fixed-borrow', action='store_true')
    run(parser.parse_args())
