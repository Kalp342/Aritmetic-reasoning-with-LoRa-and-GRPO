"""Single-GPU LoRA + GRPO training and deterministic inference."""
import argparse, csv, json, os, time
from pathlib import Path
from reward import PROMPTS, messages, parse_answer, product_trace, reverse_product_trace

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
MODEL_REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
CAP = 1_000_000

def trainable_parameters(model):
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not 0 < count <= CAP:
        raise ValueError(f'Expected 1 to {CAP:,} trainable parameters, found {count:,}')
    print(f'Trainable parameters: {count:,}')
    return count

def set_adapter_base(model):
    for config in model.peft_config.values():
        config.base_model_name_or_path = MODEL
        config.revision = MODEL_REVISION

def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available(): raise RuntimeError('Select a GPU runtime.')
    # V100/T4 do not support native BF16. No FlashAttention or vLLM required.
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    source = os.environ.get('PROJECT2_MODEL_SOURCE', MODEL)
    model_kwargs = {} if Path(source).is_dir() else {'revision': MODEL_REVISION}
    tok = AutoTokenizer.from_pretrained(source, padding_side='left', **model_kwargs)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        source, torch_dtype=dtype, attn_implementation='sdpa', **model_kwargs
    ).to('cuda')
    return model, tok, bf16

def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    from reward import arithmetic_reward, digit_reward, distance_reward
    set_seed(a.seed)
    model,tok,bf16=load_base()
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            task_type='CAUSAL_LM', r=a.rank, lora_alpha=2*a.rank,
            target_modules=['q_proj', 'v_proj'], lora_dropout=0.0, bias='none',
        ))
    set_adapter_base(model)
    # FP32 trainable adapters are important for FP16 gradient scaling.
    for p in model.parameters():
        if p.requires_grad: p.data=p.data.float()
    n = trainable_parameters(model)
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    provided_rows = tuple(rows)
    if a.train_difficulty:
        rows = [row for row in rows if row['difficulty'] in a.train_difficulty]
    if a.train_form == 'product-minus' or a.product_repeat > 1:
        from trace_reward import PRODUCT_MINUS
        family = [row for row in rows if PRODUCT_MINUS.fullmatch(row['expression'])]
        if a.train_form == 'product-minus':
            rows = family
        rows += family * (a.product_repeat - 1)
    if a.sum_product_repeat > 1:
        from trace_reward import ADD_PRODUCT
        family = [row for row in rows if ADD_PRODUCT.fullmatch(row['expression'])]
        rows += family * (a.sum_product_repeat - 1)
    if not rows:
        raise ValueError('No training rows match the requested difficulties')
    examples = [
        {'prompt': messages(row['expression'], a.prompt), 'answer': int(row['answer']), 'expression': row['expression']}
        for row in rows
    ]
    if a.reward == 'product_digit':
        from digit_curriculum import build_digit_examples, load_partial_digit_prefixes
        from digit_policy import train as train_one_token
        from linked_labels import load_verified_steps
        verified = load_verified_steps(a.conditioning_prefixes, provided_rows, 'product') if a.conditioning_prefixes else {}
        partial = load_partial_digit_prefixes(a.partial_digit_prefixes, provided_rows) if a.partial_digit_prefixes else {}
        examples = build_digit_examples(rows, verified, partial, a.prompt)
        print(f'Training on {len(examples)} next-digit contexts from the original questions.')
        train_one_token(model, tok, bf16, a, examples, n, MODEL_REVISION)
        return
    elif a.conditioning_prefixes:
        from linked_labels import load_verified_steps
        kind = 'product' if a.prompt in ('borrow', 'column_product', 'reverse_product') else 'partial'
        verified = load_verified_steps(a.conditioning_prefixes, provided_rows, kind)
        answers = {row['expression']: row['answer'] for row in rows}
        conditioned = []
        for expression, step in verified.items():
            if expression in answers:
                prefix = messages(expression, a.prompt)
                if a.prompt == 'column_product':
                    prefix[-1]['content'] = product_trace(step)
                elif a.prompt == 'reverse_product':
                    prefix[-1]['content'] = reverse_product_trace(step)
                else:
                    prefix[-1]['content'] = f'STEP: {step}'
                conditioned.append({'prompt': prefix, 'answer': int(answers[expression]), 'expression': expression})
        examples.extend(conditioned * a.conditioning_repeat)
        print(f'Training with {len(conditioned)} verified conditioning prefixes, each used {a.conditioning_repeat} times.')
        if a.reward == 'borrow_interleaved':
            for entry in examples:
                entry['prefix_length'] = -1
            partial_steps = []
            for expression, step in verified.items():
                if expression not in answers:
                    continue
                for position in range(1, len(step)):
                    prefix = messages(expression, a.prompt)
                    prefix[-1]['content'] = f'STEP: {step[:position]}'
                    partial_steps.append({'prompt': prefix,'answer':int(answers[expression]),
                                          'expression':expression,'prefix_length':position})
            examples.extend(partial_steps * 2)
            print(f'Interleaving {len(partial_steps)} partial product prefixes with ordinary full completions.')
    ds = Dataset.from_list(examples)
    cfg = GRPOConfig(
        output_dir=str(a.output), max_steps=a.steps, per_device_train_batch_size=a.micro_batch,
        gradient_accumulation_steps=a.grad_accum, num_generations=a.group_size,
        max_prompt_length=a.prompt_tokens, max_completion_length=a.completion_tokens,
        learning_rate=a.lr, temperature=a.temperature, top_p=1.0, top_k=None, beta=a.beta,
        loss_type='grpo', num_iterations=1, fp16=not bf16, bf16=bf16,
        gradient_checkpointing=a.gradient_checkpointing,
        gradient_checkpointing_kwargs={'use_reentrant': False}, use_vllm=False, logging_steps=5,
        save_strategy='no' if a.save_steps == 0 else 'steps', save_steps=max(1, a.save_steps),
        report_to='none', remove_unused_columns=False, seed=a.seed,
    )
    if a.reward == 'reverse_product':
        from digit_curriculum import reverse_product_reward
        reward_func = reverse_product_reward
    elif a.reward == 'borrow_interleaved':
        from digit_curriculum import borrow_interleaved_reward
        reward_func = borrow_interleaved_reward
    elif a.reward == 'borrow':
        from trace_reward import borrow_reward
        reward_func = borrow_reward
    elif a.reward == 'column_product':
        from trace_reward import column_product_reward
        reward_func = column_product_reward
    elif a.reward == 'product_step':
        from trace_reward import product_step_reward
        reward_func = product_step_reward
    elif a.reward in ('equations', 'product_progress', 'columns'):
        from trace_reward import equation_reward
        reward_func = equation_reward
        if a.reward == 'product_progress':
            reward_func = [equation_reward, digit_reward]
        elif a.reward == 'columns':
            from trace_reward import column_reward
            reward_func = column_reward
    else:
        reward_func = {'starter': arithmetic_reward, 'distance': distance_reward, 'digit': digit_reward}[a.reward]
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=reward_func, train_dataset=ds)
    start=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.save_model(str(a.output/'adapter')); tok.save_pretrained(str(a.output/'adapter'))
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'history.json').write_text(json.dumps(trainer.state.log_history,indent=2))
    stats = {
        'trainable_parameters': n, 'seconds': time.monotonic() - start,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'gpu': torch.cuda.get_device_name(), 'base_revision': MODEL_REVISION,
        'rank': model.peft_config['default'].r,
        'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(a).items()},
    }
    (a.output/'stats.json').write_text(json.dumps(stats,indent=2)); print(stats)

def predict(a):
    import torch
    from peft import PeftModel
    model,tok,_=load_base()
    if a.adapter: model=PeftModel.from_pretrained(model,str(a.adapter))
    model.eval(); model.config.use_cache=True
    with open(a.data,newline='') as f: rows=list(csv.DictReader(f))
    if a.limit: rows=rows[:a.limit]
    preds=[]; traces=[]
    for i in range(0,len(rows),a.batch):
        batch=rows[i:i+a.batch]
        prompts, prefixes = [], []
        for row in batch:
            conversation = messages(row['expression'], a.prompt)
            continuation = conversation[-1]['role'] == 'assistant'
            prefixes.append(conversation[-1]['content'] if continuation else '')
            prompts.append(tok.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=not continuation,
                continue_final_message=continuation,
            ))
        inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids = model.generate(
                **inputs, max_new_tokens=a.max_new_tokens, do_sample=False,
                num_beams=1, num_return_sequences=1, pad_token_id=tok.pad_token_id, use_cache=True,
            )
        texts=tok.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        for row, prefix, generated in zip(batch, prefixes, texts):
            completion = prefix + generated
            prediction = parse_answer(completion)
            preds.append({'id': row['id'], 'answer': prediction})
            traces.append({'id': row['id'], 'completion': completion, 'prediction': prediction})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','answer']); w.writeheader(); w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in traces))
    if rows and 'answer' in rows[0]:
        for level in ('all','easy','medium','hard'):
            pairs=[(r,p) for r,p in zip(rows,preds) if level=='all' or r['difficulty']==level]
            if pairs: print(f'{level}: {sum(int(r["answer"])==p["answer"] for r,p in pairs)/len(pairs):.2%} (n={len(pairs)})')
    print(f'Saved {len(preds)} predictions to {a.output}')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='mode', required=True)
    training = commands.add_parser('train')
    training.add_argument('--data', type=Path, default=Path('train.csv'))
    training.add_argument('--output', type=Path, default=Path('run'))
    training.add_argument('--steps', type=int, default=150)
    training.add_argument('--rank', type=int, default=8)
    training.add_argument('--lr', type=float, default=2e-5)
    training.add_argument('--seed', type=int, default=42)
    training.add_argument('--init-adapter', type=Path)
    training.add_argument('--reward', choices=(
        'starter', 'distance', 'digit', 'equations', 'product_progress', 'columns', 'borrow', 'product_step',
        'column_product',
        'product_digit', 'reverse_product',
        'borrow_interleaved',
    ), default='starter')
    training.add_argument('--group-size', type=int, default=4)
    training.add_argument('--micro-batch', type=int, default=2)
    training.add_argument('--grad-accum', type=int, default=4)
    training.add_argument('--completion-tokens', type=int, default=64)
    training.add_argument('--prompt-tokens', type=int, default=128)
    training.add_argument('--temperature', type=float, default=0.9)
    training.add_argument('--beta', type=float, default=0.02)
    training.add_argument('--save-steps', type=int, default=0)
    training.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction, default=True)
    training.add_argument('--prompt', choices=PROMPTS, default='starter')
    training.add_argument('--train-difficulty', choices=('easy', 'medium', 'hard'), nargs='+')
    training.add_argument('--train-form', choices=('product-minus',))
    training.add_argument('--product-repeat', type=int, default=1)
    training.add_argument('--sum-product-repeat', type=int, default=1)
    training.add_argument('--conditioning-prefixes', type=Path)
    training.add_argument('--partial-digit-prefixes', type=Path)
    training.add_argument('--digit-actions-only', action='store_true')
    training.add_argument('--digit-logit-span', type=float,
                          help='Training-only digit logit range after temperature scaling (default 4 with borrow)')
    training.add_argument('--digit-reference', choices=('base', 'initial'),
                          help='KL reference for one-digit groups (default initial with borrow and digit-only actions)')
    training.add_argument('--conditioning-repeat', type=int, default=1)
    prediction = commands.add_parser('predict')
    prediction.add_argument('--data', type=Path, default=Path('validation.csv'))
    prediction.add_argument('--adapter', type=Path)
    prediction.add_argument('--output', type=Path, default=Path('predictions.csv'))
    prediction.add_argument('--batch', type=int, default=8)
    prediction.add_argument('--limit', type=int, default=0)
    prediction.add_argument('--max-new-tokens', type=int, choices=range(1, 129), default=64, metavar='1..128')
    prediction.add_argument('--prompt', choices=PROMPTS, default='starter')
    args = parser.parse_args()
    if args.mode == 'train':
        if min(args.product_repeat, args.sum_product_repeat, args.conditioning_repeat) < 1:
            parser.error('The training repeat counts must be positive')
        if args.conditioning_prefixes and args.prompt not in ('place_values', 'borrow', 'column_product', 'reverse_product'):
            parser.error('--conditioning-prefixes requires a prompt that supports training prefixes')
        if args.reward == 'reverse_product' and args.prompt != 'reverse_product':
            parser.error('The reverse_product reward requires the reverse_product prompt')
        if args.reward == 'product_digit' and args.prompt not in ('reverse_product', 'borrow'):
            parser.error('The product_digit reward requires the reverse_product or borrow prompt')
        if args.reward == 'borrow_interleaved' and (args.prompt != 'borrow' or not args.conditioning_prefixes):
            parser.error('The borrow_interleaved reward requires the borrow prompt and verified training prefixes')
        if (args.partial_digit_prefixes or args.digit_actions_only) and args.reward != 'product_digit':
            parser.error('Digit-prefix and action options require the one-token product_digit reward')
        if args.partial_digit_prefixes and args.prompt != 'reverse_product':
            parser.error('Partial digit prefixes currently use the reverse_product format')
        if args.digit_logit_span is not None and (args.digit_logit_span <= 0 or not args.digit_actions_only):
            parser.error('--digit-logit-span requires a positive value and --digit-actions-only')
        if args.digit_actions_only and args.prompt == 'borrow' and args.digit_logit_span is None:
            args.digit_logit_span = 4.0
        if args.digit_reference is None:
            args.digit_reference = 'initial' if args.digit_actions_only and args.prompt == 'borrow' else 'base'
        if args.digit_reference == 'initial' and not args.digit_actions_only:
            parser.error('--digit-reference initial requires --digit-actions-only')
    (train if args.mode == 'train' else predict)(args)
