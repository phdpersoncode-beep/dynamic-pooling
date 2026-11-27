"""Verify streaming state against independent, unpadded HourglassLM.forward prefixes."""
import argparse
import json
from collections import defaultdict

import torch

from cache_session import weights_hash
from hierarchy_v2 import fingerprint
from hourglass import STACK_NAMES
from inference import greedy_decode_cached_batched, greedy_decode_naive, logit_tolerance, untrained_model
from prefill import prefix_tensors
from scripts.runtime_info import runtime_info
from scripts.v2_rules import previous_x7
from tokenizer import Tokenizer


def streams(tok, length):
    # Include rare L3 closes, repeated closes, long open spans, and asynchronous EOS.
    patterns = [
        "x255 x7 b1 x9 x1 b2 x2 b3",
        "x0 x7 x3 x8 x4 x3 x2 x1 x255 b1 x2 b2 b3",
        "b3 b3 b2 x7 b1 x9 b1",
    ]
    rows = []
    for pattern, stop in zip(patterns, (length, length - 2, length // 2)):
        body = pattern.split()
        symbols = ["SOS"] + (body * stop)[:stop - 2] + ["EOS"]
        rows.append(tok.encode(symbols) + [tok.eos_id] * (length - stop))
    return torch.tensor(rows).T.contiguous()


@torch.inference_mode()
def verify(model, tok, data, generation_steps=8):
    """Raise at the first violation and report observed maxima for passing runs."""
    t_count, batch = data.shape
    states = [tok.init_group_state() for _ in range(batch)]
    cache = model.init_state_batched(batch)
    active = torch.ones(batch, dtype=torch.bool, device=data.device)
    lengths = [0] * batch
    maxima = defaultdict(float)
    comparisons = defaultdict(int)

    def check(kind, actual, expected, where):
        eps_dtype = model.word_emb.weight.dtype
        tol = logit_tolerance(eps_dtype, expected.abs().amax())
        torch.testing.assert_close(actual, expected, atol=tol, rtol=0,
                                   msg=lambda msg: f"{where} {kind}: {msg}")
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            raise AssertionError(f"{where} {kind}: nonfinite values")
        error = (actual.double() - expected.double()).abs().max().item()
        maxima[kind] = max(maxima[kind], error)
        comparisons[kind] += 1

    for t, tokens in enumerate(data):
        if not active.any():
            break
        events = [tok.group(token, states[b]) if active[b] else (0, 0, 0)
                  for b, token in enumerate(tokens.tolist())]
        closes = torch.tensor(events, device=data.device).T
        step_trace = {}
        logits = model.step_batched(cache, tokens, *closes, active=active, _trace=step_trace)
        # Keep the original batch layout for the logit oracle. An additional
        # unpadded forward below exposes each member's real coarse-state rows.
        prefix = data[:t + 1]
        batched = model(prefix, *tok.group_sequence(prefix, sequence_dim=0))[-1]
        check("batched_logits", logits[0, active], batched[active], f"step {t}")
        if not torch.equal(logits[0, active].argmax(-1), batched[active].argmax(-1)):
            raise AssertionError(f"step {t}: batched greedy choice differs")
        masks = [active, *(c.bool() & active for c in closes)]
        for name, level in zip(STACK_NAMES, (0, 1, 2, 3, 2, 1, 0)):
            if masks[level].any():
                if name not in step_trace or not torch.equal(step_trace[name][1], masks[level]):
                    raise AssertionError(f"step {t}, {name}: incorrect active members")
            elif name in step_trace:
                raise AssertionError(f"step {t}, {name}: unexpected stack advance")
        for b in range(batch):
            lengths[b] += int(active[b])
            prefix = data[:lengths[b], b:b + 1]
            reference_events = tok.group_sequence(prefix, sequence_dim=0)
            if active[b] and events[b] != tuple(int(c[-1, 0]) for c in reference_events):
                raise AssertionError(f"step {t}, member {b}: causal rule differs")
            expected, trace, kv = prefix_tensors(model, prefix, *reference_events)
            where = f"step {t}, member {b}"
            if active[b]:
                check("logits", logits[:, b], expected[:, 0], where)
                if logits[0, b].argmax() != expected[0, 0].argmax():
                    raise AssertionError(f"{where}: greedy choice differs")

            for name, field in zip(STACK_NAMES, ("h0", "h1", "h2", "h3", "e2", "f1", "g0")):
                hidden = trace[field][:, 0]
                if name in step_trace:
                    out, real = step_trace[name]
                    if real[b]:
                        check("activation", out[0, b], hidden[-1], f"{where}, {name}")
                valid = cache['valid'][name][:cache['fill'][name], b]
                if len(model.stacks[name]) and int(valid.sum()) != len(hidden):
                    raise AssertionError(f"{where}, {name}: incorrect real-slot count")
                for i in range(len(model.stacks[name])):
                    for store, ref in zip(("k", "v"), kv[name, i]):
                        actual = cache[store][name][i][:len(valid), b][valid]
                        check(store, actual, ref[:, 0], f"{where}, {name}, layer {i}")

            for level, field in enumerate(("h0", "h1", "h2"), 1):
                boundary = trace['boundaries'][level - 1][0].nonzero().flatten()
                start = int(boundary[-1]) + 1 if len(boundary) else 0
                pending = trace[field][start:, 0].to(cache['accum_dtype'])
                if cache[f'l{level}_cnt'][b] != len(pending):
                    raise AssertionError(f"{where}, L{level}: incorrect open count")
                check("open_sum", cache[f'l{level}_sum'][0, b], pending.sum(0), f"{where}, L{level}")
            for field in ("h3", "e2", "f1"):
                check("latest", cache[field + '_last'][0, b], trace[field][-1, 0], f"{where}, {field}")
        active = active & (tokens != tok.eos_id)

    # Exercise the public decoders on open prefixes, including both prefill paths.
    prompt = data[:min(4, t_count)]
    naive = greedy_decode_naive(model, tok, prompt, generation_steps)
    for prefill in ('stream', 'parallel'):
        cached = greedy_decode_cached_batched(model, tok, prompt, generation_steps, prefill=prefill)
        for actual, expected in zip(cached, naive):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    return {"max_abs": dict(maxima), "comparisons": dict(comparisons), "lengths": lengths,
            "greedy_mismatches": 0, "generation_steps": len(naive[0]) - len(prompt)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=["gpt2", "txl"], default="gpt2")
    parser.add_argument("--attention", choices=["eager", "sdpa"], default="eager")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64", "float16", "bfloat16"], default="float32")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--length", type=int, default=48)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.length < 8 or args.threads < 1:
        parser.error("length must be >= 8 and threads must be positive")
    torch.set_num_threads(args.threads)
    model, tok, config = untrained_model(args.backbone, args.seed, args.attention, args.device,
                                         getattr(torch, args.dtype))
    data = streams(tok, args.length).to(args.device)
    results = {}
    for rule in (None, previous_x7):
        tok = Tokenizer(group_rule=rule)
        results[tok.group_rule_name or "literal"] = verify(model, tok, data)
    print(json.dumps({"options": vars(args), "model": config, "weights_sha256": weights_hash(model),
                      "tokens_sha256": fingerprint(data.T.tolist()), "runtime": runtime_info(),
                      "results": results}, indent=2))


if __name__ == "__main__":
    main()
