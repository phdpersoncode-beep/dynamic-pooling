"""Decode a symbolic prompt, optionally verifying against full-prefix inference."""
import argparse
import json
import torch
from inference import load_trained, untrained_model, greedy_decode_cached_batched, greedy_decode_naive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--checkpoint')
    source.add_argument('--untrained', choices=['gpt2', 'txl'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--attention', choices=['eager', 'sdpa'])
    parser.add_argument('--prompt', default='SOS x1 b1 x2 b2 x3 b3')
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--dtype', choices=['float32', 'float64', 'bfloat16'], default='float32')
    parser.add_argument('--backend', choices=['cached', 'naive'], default='cached')
    parser.add_argument('--prefill', choices=['stream', 'parallel'], default='stream')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--ignore-eos', action='store_true')
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    options = dict(device=args.device, dtype=getattr(torch, args.dtype))
    if args.untrained:
        model, tok, _ = untrained_model(args.untrained, args.seed, args.attention or 'eager', **options)
    else:
        if args.attention:
            parser.error("checkpoint config selects attention; --attention requires --untrained")
        model, tok, _ = load_trained(args.checkpoint or 'checkpoints/overfit32.pt', **options)
    prompt = torch.tensor(tok.encode(args.prompt.split()), dtype=torch.long, device=args.device)[:, None]
    methods = {'cached': greedy_decode_cached_batched, 'naive': greedy_decode_naive}
    def run(backend):
        options = {'prefill': args.prefill} if backend == 'cached' else {}
        return methods[backend](model, tok, prompt, args.max_new_tokens, not args.ignore_eos, **options)[0]
    output = run(args.backend)
    result = {'tokens': tok.decode(output[:, 0]), 'device': str(output.device), 'dtype': args.dtype,
              'backbone': model.backbone, 'attention': model.attention, 'backend': args.backend, 'prefill': args.prefill if args.backend == 'cached' else None}
    if args.verify:
        other = 'naive' if args.backend == 'cached' else 'cached'
        reference = run(other)
        result['naive_cached_tokens_match'] = torch.equal(output, reference)
    print(json.dumps(result, indent=2))
    if args.verify and not result['naive_cached_tokens_match']:
        raise SystemExit('naive/cached token mismatch')


if __name__ == '__main__': main()
