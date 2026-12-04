"""Decode a symbolic prompt, optionally verifying against full-prefix inference."""
import argparse
import json
import torch
from inference import load_trained, greedy_decode_cached_batched, greedy_decode_naive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/overfit32.pt')
    parser.add_argument('--prompt', action='append', help='symbolic prompt; repeat for an equal-length batch')
    parser.add_argument('--compact-finished', action='store_true',
                        help='remove EOS-finished rows during cached decoding')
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
    model, tok, _ = load_trained(args.checkpoint, device=args.device, dtype=getattr(torch, args.dtype))
    prompts = [tok.encode(s.split()) for s in (args.prompt or ['SOS x1 b1 x2 b2 x3 b3'])]
    if len({len(row) for row in prompts}) != 1:
        parser.error('batched prompts must have equal lengths')
    prompt = torch.tensor(prompts, dtype=torch.long, device=args.device).T.contiguous()
    methods = {'cached': greedy_decode_cached_batched, 'naive': greedy_decode_naive}
    def run(backend):
        options = {}
        if backend == 'cached':
            options = dict(prefill=args.prefill, compact_finished=args.compact_finished)
        return methods[backend](model, tok, prompt, args.max_new_tokens, not args.ignore_eos, **options)[0]
    output = run(args.backend)
    decoded = [tok.decode(row) for row in output.T]
    result = {'tokens': decoded[0] if len(decoded) == 1 else decoded,
              'device': str(output.device), 'dtype': args.dtype,
              'backend': args.backend, 'prefill': args.prefill if args.backend == 'cached' else None}
    if args.verify:
        other = 'naive' if args.backend == 'cached' else 'cached'
        reference = run(other)
        result['naive_cached_tokens_match'] = torch.equal(output, reference)
    print(json.dumps(result, indent=2))
    if args.verify and not result['naive_cached_tokens_match']:
        raise SystemExit('naive/cached token mismatch')


if __name__ == '__main__': main()
