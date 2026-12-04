"""Measure an EOS-staggered greedy batch through the public decoder. One mode per process."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch

import prefill
from inference import eos_lengths, greedy_decode_cached_batched, greedy_decode_naive, load_trained
from scripts.benchmark_phases import synchronize


def cuda_peaks(device):
    if device.type == 'cuda':
        return dict(allocated=torch.cuda.max_memory_allocated(device),
                    reserved=torch.cuda.max_memory_reserved(device))
    return {}


@torch.inference_mode()
def measure(model, tok, prompt, args):
    device = prompt.device
    widths = []
    boundary = None
    first_peak = {}

    def end_prefill():
        nonlocal boundary, first_peak
        synchronize(device)
        boundary = time.perf_counter()
        first_peak = cuda_peaks(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

    # Full-prefix and streamed decoders expose the last prompt logits at the
    # return of forward/step. Parallel prefill also needs to construct the cache.
    def track(method, prompt_calls, input_index):
        remaining = prompt_calls

        def measured(*inputs, **kwargs):
            nonlocal remaining
            if boundary is not None:
                widths.append(inputs[input_index].shape[-1])
            result = method(*inputs, **kwargs)
            if remaining:
                remaining -= 1
                if remaining == 0:
                    end_prefill()
            return result

        return measured

    with ExitStack() as stack:
        if args.mode == 'naive':
            stack.enter_context(patch.object(model, 'forward', track(model.forward, 1, 0)))
        else:
            parallel = args.prefill == 'parallel' and (
                args.mode == 'compact' or not bool((prompt == tok.eos_id).any()))
            if parallel:
                stack.enter_context(patch.object(prefill, 'prefill_batched',
                                                track(prefill.prefill_batched, 1, 1)))
            stack.enter_context(patch.object(model, 'step_batched',
                                            track(model.step_batched, 0 if parallel else len(prompt), 1)))
        synchronize(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        if args.mode == 'naive':
            output = greedy_decode_naive(model, tok, prompt, args.steps)
        else:
            output = greedy_decode_cached_batched(model, tok, prompt, args.steps, prefill=args.prefill,
                                                  compact_finished=args.mode == 'compact')
        synchronize(device)
        end = time.perf_counter()
    return output, dict(prefill_ms=1e3 * (boundary - start), decode_ms=1e3 * (end - boundary),
                        decode_rows=widths, prefill_peak_bytes=first_peak, decode_peak_bytes=cuda_peaks(device))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', required=True, choices=['naive', 'dense', 'compact'])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--dtype', choices=['float32', 'bfloat16'], default='float32')
    ap.add_argument('--checkpoint', default='checkpoints/overfit32.pt')
    ap.add_argument('--prefill', choices=['stream', 'parallel'], default='stream')
    ap.add_argument('--prompt', action='append', required=True, help='repeat for each equal-length request')
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--repeats', type=int, default=3)
    args = ap.parse_args()
    if min(args.steps, args.repeats) < 1:
        ap.error('steps and repeats must be positive')
    torch.set_num_threads(1)
    model, tok, _ = load_trained(args.checkpoint, device=args.device, dtype=getattr(torch, args.dtype))
    rows = [tok.encode(s.split()) for s in args.prompt]
    if not rows[0] or len({len(s) for s in rows}) != 1 or all(tok.eos_id in s for s in rows):
        ap.error('need equal nonempty prompts and at least one unfinished request')
    prompt = torch.tensor(rows, device=args.device).T.contiguous()
    trials, outputs = [], []
    measure(model, tok, prompt, args)  # warm up before timing
    for _ in range(args.repeats):
        output, sample = measure(model, tok, prompt, args)
        trials.append(sample)
        outputs.append(tuple(x.cpu() for x in output))
        del output
    oracle = greedy_decode_naive(model, tok, prompt, args.steps)
    oracle = tuple(x.cpu() for x in oracle)
    for trial, output in zip(trials, outputs):
        trial['matches_full_prefix'] = all(torch.equal(a, b) for a, b in zip(output, oracle))
    matches = all(t['matches_full_prefix'] for t in trials)
    tokens = outputs[-1][0]
    report = dict(settings=vars(args), torch=str(torch.__version__), cuda=torch.version.cuda,
                  device_name=torch.cuda.get_device_name(prompt.device) if prompt.is_cuda else 'CPU',
                  checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                  median_prefill_ms=statistics.median(t['prefill_ms'] for t in trials),
                  median_decode_ms=statistics.median(t['decode_ms'] for t in trials),
                  trials=trials, matches_full_prefix=matches,
                  tokens=tokens.T.tolist(), eos_lengths=eos_lengths(tokens, tok.eos_id).tolist())
    if not matches:
        report['oracle_tokens'] = oracle[0].T.tolist()
        first = next(i for i, t in enumerate(trials) if not t['matches_full_prefix'])
        report['first_mismatching_trial'] = first
        report['mismatching_tokens'] = outputs[first][0].T.tolist()
    print(json.dumps(report))
    if not matches:
        raise SystemExit('full-prefix mismatch; see report')


if __name__ == '__main__':
    main()
