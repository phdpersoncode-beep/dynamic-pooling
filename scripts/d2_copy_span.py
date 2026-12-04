"""Replay D1 checkpoints or run the predeclared matched D2 span comparison on CPU."""

import argparse
import csv
import json
import random
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from cache_session import weights_hash
from hierarchy_v2 import fingerprint, linearize, load_dataset, validate
from scripts.run_v2_learning import CONFIG, build, read_checkpoint
from scripts.runtime_info import runtime_info
from tokenizer import Tokenizer


FIXTURES = Path('docs/v2_learning_final')
TASKS = ('l1_repeat', 'l2_copy', 'l3_copy')
SPANS = (2, 3)
SEEDS = (0, 1, 2)
BATCH = 16
STEPS = (50, 200)


def variant(example, span, distractor=None):
    """Retain the D1 source identity and optionally transplant only the distractor."""
    task = example['task']
    top = example['tree'][0]
    if task == 'l1_repeat':
        tree = [[[[leaf[0]] * (1 + span) for leaf in top[0]]]]
    else:
        rng = random.Random(f"d2-span-v1/{task}/{example['seed']}")
        noise_top = (distractor or example)['tree'][0]
        if task == 'l2_copy':
            source = [top[0][0]]
        else:
            source = top[0]
        leaves = [leaf + [f'x{rng.randrange(16)}' for _ in range(span - 2)] for leaf in source]
        if task == 'l2_copy':
            tree = [[[leaves[0], noise_top[0][1], leaves[0]]]]
        else:
            tree = [[leaves, noise_top[1], leaves]]
    symbols = linearize(tree)
    validate(symbols)
    return symbols


def fixtures(task, tok):
    groups = {}
    identities = set()
    for split in ('train', 'validation', 'test'):
        dataset = load_dataset(FIXTURES / f'{task}-{split}.json')
        assert dataset['tokenizer'] == tok.to_meta()
        groups[split] = dataset['examples']
        current = {e['source_id'] for e in groups[split]}
        assert len(current) == len(groups[split]) and current.isdisjoint(identities)
        identities.update(current)
    return groups


def datasets(task, groups, span):
    views = {s: [variant(e, span) for e in examples] for s, examples in groups.items()}
    vocab = {s for seq in views['train'] for s in seq}
    assert all(set(seq) <= vocab for split in ('test', 'validation') for seq in views[split])
    # The ordered D1 source is a prefix of each extended leaf, so it still identifies the split.
    original_span = 3 if task == 'l1_repeat' else 2
    if span == original_span:
        assert all(views[s] == [e['symbols'] for e in ex] for s, ex in groups.items())
    del views['validation']
    if task != 'l1_repeat':
        familiar = groups['train'][:len(groups['test'])]
        novel = groups['test']
        views['train_paired'] = views['train'][:len(novel)]
        views['train_source_test_noise'] = [variant(a, span, b) for a, b in zip(familiar, novel)]
        views['test_source_train_noise'] = [variant(b, span, a) for a, b in zip(familiar, novel)]
    return views


def encode(sequences, tok):
    return torch.tensor([tok.encode(seq) for seq in sequences]).T.contiguous()


def region_start(task, symbols):
    marker = 'b2' if task == 'l3_copy' else 'b1'
    last = max(i for i, s in enumerate(symbols) if s == marker)
    return last + (2 if task == 'l1_repeat' else 1)


@torch.inference_mode()
def score(model, task, sequences, tok, alternative=None):
    """Greedy rollout from the gold prompt, measuring the first divergence in region order."""
    data = encode(sequences, tok)
    start = region_start(task, sequences[0])
    assert all(region_start(task, seq) == start for seq in sequences)
    prefix = data[:start]
    target = data[start:-2]
    for _ in target:
        events = tok.group_sequence(prefix, sequence_dim=0)
        token = model(prefix, *events)[-1].argmax(-1)
        prefix = torch.cat([prefix, token.unsqueeze(0)])
    wrong = prefix[start:] != target
    failed = wrong.any(0)
    first = wrong[:, failed].long().argmax(0) if failed.any() else torch.empty(0, dtype=torch.long)
    counts = torch.bincount(first, minlength=len(target)).tolist()
    result = dict(n=data.shape[1], exact=int((~failed).sum()), first_errors=' '.join(map(str, counts)))
    if alternative is not None:
        foil = encode(alternative, tok)[start:-2]
        assert foil.shape == target.shape and (foil != target).any(0).all()
        result['alternative_exact'] = int((prefix[start:] == foil).all(0).sum())
    return result


def replay(tok, write, swap=False):
    journal = {r['case']: r for r in map(json.loads, (FIXTURES/'results.jsonl').read_text().splitlines())}
    for task in TASKS:
        groups = fixtures(task, tok)
        span = 3 if task == 'l1_repeat' else 2
        if swap and task == 'l1_repeat':
            continue
        if swap:
            views = datasets(task, groups, span)
            del views['train']
        else:
            views = {s: [e['symbols'] for e in groups[s]] for s in ('train', 'test')}
        for seed in SEEDS:
            for kind in ('hierarchy', 'flat'):
                case = f'{task}-{kind}-{seed}'
                record = journal[case]
                model = build(kind, seed).eval()
                model.load_state_dict(read_checkpoint(record['checkpoint'])['state_dict'])
                assert weights_hash(model) == record['weights_hash']
                for split, sequences in views.items():
                    alternative = views['train_paired'] if swap and split in ('test', 'test_source_train_noise') else None
                    result = score(model, task, sequences, tok, alternative)
                    if split == 'test':
                        assert result['exact'] / result['n'] == record['metrics']['test']['generated_region_exact_match']
                    write(dict(task=task, model=kind, seed=seed, step=200, span=span, split=split, **result))


@torch.inference_mode()
def block_macs(model, inputs):
    """Same forward-only estimate as D1, for one member of a homogeneous-length batch."""
    lengths = []
    with ExitStack() as hooks:
        for stack in model.stacks.values():
            for layer in stack:
                hook = layer.register_forward_pre_hook(lambda _, x: lengths.append(x[0].shape[0]))
                hooks.callback(hook.remove)
        model(*(x[:-1, :1] for x in inputs))
    d, inner = CONFIG['d_model'], CONFIG['d_inner']
    return sum(n * (5*d*d + 2*d*inner) + 2*n*n*d for n in lengths)


def train(task, views, kind, seed, tok, write_score, write_budget):
    model = build(kind, seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    # An independent sampler keeps model initialization and evaluation out of the batch RNG.
    sampler = torch.Generator().manual_seed(1000 + seed)
    batches = {}
    cost = {}
    for span in SPANS:
        data = encode(views[span]['train'], tok)
        batches[span] = (data, *tok.group_sequence(data, sequence_dim=0))
        cost[span] = block_macs(model, batches[span])
    seconds = 0.
    macs = tokens = 0
    schedule = []
    for step in range(1, STEPS[-1] + 1):
        start = time.perf_counter()
        span = SPANS[(step - 1) % len(SPANS)]
        data, *events = batches[span]
        ids = torch.randint(data.shape[1], (BATCH,), generator=sampler)
        opt.zero_grad()
        _, loss = model(data[:-1, ids], *(c[:-1, ids] for c in events), target=data[1:, ids])
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        seconds += time.perf_counter() - start
        macs += BATCH * cost[span]
        tokens += (len(data) - 1) * BATCH
        schedule.append((span, ids.tolist()))
        if step in STEPS:
            model.eval()
            write_budget(dict(task=task, model=kind, seed=seed, step=step,
                              train_seconds=round(seconds, 4), target_tokens=tokens, forward_block_macs=macs,
                              active_params=sum(p.numel() for p in model.parameters() if p.grad is not None),
                              schedule_sha256=fingerprint(schedule)))
            for eval_span in SPANS:
                for split, sequences in views[eval_span].items():
                    result = score(model, task, sequences, tok)
                    write_score(dict(task=task, model=kind, seed=seed, step=step,
                                     span=eval_span, split=split, **result))
            model.train()


def csv_output(files, path, columns):
    stream = files.enter_context(path.open('w', newline=''))
    writer = csv.DictWriter(stream, fieldnames=columns.split(), lineterminator='\n')
    writer.writeheader()
    return writer.writerow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('replay', 'train', 'archive-swap'))
    parser.add_argument('--output', type=Path, default=Path('experiments/d2-copy-span'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    tok = Tokenizer()
    started = time.perf_counter()
    manifest = dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    runtime=runtime_info(), device='cpu', dtype='float32', datasets={})
    with ExitStack() as files:
        columns = 'task model seed step span split n exact first_errors'
        if args.mode == 'archive-swap':
            columns += ' alternative_exact'
        write = csv_output(files, args.output/f'{args.mode}.csv', columns)
        if args.mode in ('replay', 'archive-swap'):
            replay(tok, write, swap=args.mode == 'archive-swap')
        else:
            budget = csv_output(files, args.output/'budget.csv',
                                'task model seed step train_seconds target_tokens forward_block_macs active_params schedule_sha256')
            for task in TASKS:
                groups = fixtures(task, tok)
                views = {span: datasets(task, groups, span) for span in SPANS}
                manifest['datasets'][task] = fingerprint(views)
                for seed in SEEDS:
                    for kind in ('hierarchy', 'flat'):
                        train(task, views, kind, seed, tok, write, budget)
                        print(f'completed {task} {kind} seed {seed}', flush=True)
    manifest['elapsed_seconds'] = round(time.perf_counter() - started, 4)
    (args.output/f'{args.mode}-run.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
