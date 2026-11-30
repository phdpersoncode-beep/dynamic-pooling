# Untrained three-level inference on CPU

All seven hourglass stacks can use Hugging Face Transformers 4.57.6 GPT-2 decoder layers. New toy training and the untrained verifier default to GPT-2 eager. Use `backbone="gpt2"` when constructing an `HourglassLM` directly. The constructor retains the historical Transformer-XL default for existing callers and checkpoint configs. Each backbone has its own weights.

Each stack uses the library's `GPT2Block`, with causal self-attention, LayerNorm, a two-layer GELU MLP and residual connections. Before the first block, the stack adds a shared learned absolute position embedding indexed by each member's real token or group count. The default context is 2,048 input tokens, configurable through `max_tokens`. A coarse stack has an extra position for its null. A cached step stores each layer's projected key and value, masks other members' padding slots, and advances coarse stacks on their close events. Parallel prefill copies the full forward pass's K/V into the same continuation state. The pooling, learned nulls and upsampling are shared by both backbones.

## Boundary DSL

The reference grammar uses exactly `x0` through `x255`. For a complete tree, `parse_tree(linearize(tree)) == tree`. A closing marker belongs to the group it closes. The reference rule closes levels 1 through the marker's level. EOS leaves open groups open.

An ordered payload vocabulary and a symbol-to-level table provide an alternative representation. For example, whitespace can emit close events directly. Level 0 suppresses a default close.

```python
from tokenizer import Tokenizer
from hierarchy_v2 import linearize, parse_tree, validate

tok = Tokenizer(
    payload_symbols=["A", "B", ",", ".", "\n"],
    close_levels={",": 1, ".": 2, "\n": 3},
)
symbols = ["SOS", "A", ",", "B", ".", "A", "\n", "EOS"]
tree = parse_tree(symbols, tok)
assert tree == [[[["A"], ["B"]], [["A"]]]]
assert linearize(tree, tok) == symbols
assert validate(symbols[:4], complete=False, tokenizer=tok)
```

The parser reads the same causal events that drive pooling. Each strict tree leaf needs at least one payload symbol before its delimiter. The nested lists hold the payload, and the original token stream preserves the exact delimiter spellings. If several tokens close the same level, `linearize` chooses the first declared closer in vocabulary order. To choose another spelling, pass a level-to-symbol mapping such as `close_symbols={1: "b1"}`. The serializer checks that the rule produces the requested close at each position. This also supports a callback that treats the same symbol differently depending on its context.

Structured datasets save the token stream and tokenizer metadata together. Saving and loading check the grammar and compare any stored tree with the parsed stream. A fresh process must register the saved name before loading a dataset that uses a causal callback. The existing v2 learning corpus uses the reference vocabulary and literal rules.

### L0 characters, L1 whitespace, L2 comma, L3 period

This example fits one character vocabulary to the input texts. Each Unicode code point is one L0 token. Within that vocabulary, `str.isspace()` selects L1 closers, the literal comma closes L1 and L2, and the literal period closes all three levels. The reserved `b1`, `b2`, and `b3` have close level zero for this scheme.

| Raw input | L1 closes | L2 closes | L3 closes | Strict tree result |
| --- | ---: | ---: | ---: | --- |
| `red fox,blue jay.` | 4 | 2 | 1 | One sentence with the clauses `red fox` and `blue jay` |
| `red fox, blue jay.  Fin.` | 8 | 3 | 2 | The space after the comma closes a leaf with no payload |
| `café\tau\u00a0lait\nici` | 3 | 0 | 0 | The suffix is still open at EOS |

The second row includes two spaces before `Fin`. The third shows a tab, a nonbreaking space, and a newline in escaped form. Raw inference consumed all three inputs. On the first input, the seven stack lengths were `19 → 5 → 3 → 2 → 3 → 5 → 19`, including SOS and EOS at token resolution and one null at each coarse resolution. Token decoding preserves whitespace exactly. Serializing the payload tree uses a regular space as the canonical L1 delimiter.

The character experiment used untrained GPT-2 eager blocks on CPU in FP32, with seed 0, width 16, two heads and one block per stack. The cache verifier compared all 63 active prefixes. Greedy choices matched throughout. The largest absolute differences were 4.77e-7 for logits and 2.98e-8 for keys and values.

```bash
uv run python -m scripts.character_boundaries
uv run python -m scripts.character_boundaries "red fox, blue jay."
```

## CPU verification

On 2026-11-27 the verifier ran seeded random weights in FP32 under Python 3.10.22 and PyTorch 2.13.0+cpu. The fixture uses width 32, two heads and stack depths `(2, 1, 2, 1, 1, 2, 2)`. The three members close at different rates and stop at different EOS positions. Each run covers the literal rule and a stateful rule that suppresses some `b1` events and creates closes on `x9`.

Every active member's next-token logits were compared with `HourglassLM.forward` on the same batched prefix. An additional independent forward on each unpadded member exposed stack outputs, every real K/V slot in every layer, open sums/counts and latest coarse outputs. The verifier checks greedy IDs exactly and uses the repository's empirical dtype-scaled threshold for floating-point comparisons. Both public prefill paths also matched naive greedy decoding through eight batched generation steps.

| Backbone | Member lengths | Max absolute logit error¹ | Max stack output error | Max K error | Max V error | Greedy mismatches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 eager | 257, 255, 128 | 1.91e-06 | 1.43e-06 | 1.19e-07 | 1.19e-07 | 0 |
| GPT-2 SDPA | 48, 46, 24 | 9.54e-07 | 9.54e-07 | 1.19e-07 | 1.19e-07 | 0 |
| Transformer-XL | 48, 46, 24 | 7.15e-07 | 9.54e-07 | 9.54e-07 | 1.19e-06 | 0 |

¹ Maximum across the two rules and both full-prefix layouts. The JSON records each comparison separately, including the model and token hashes. [GPT-2 eager](gpt2-eager/parity.json) · [GPT-2 SDPA](gpt2-sdpa/parity.json) · [Transformer-XL](txl-eager/parity.json)

Previously retained trained-checkpoint runs include FP32 threshold violations and a backend-dependent BF16 greedy mismatch. Those cases remain covered by the original regression suite. [Precision evidence](../inference_precision.md)

## Timing

The identical teacher-forced workload used a 64-token prompt, 32 continuation tokens, batch size 3 and one CPU thread on an Intel Xeon Platinum 8573C. Each mode ran in a separate process with one warm-up and five timed repeats. The workers checked their model weight hashes. Times below are medians in milliseconds for the entire batch. Peak resident memory includes the worker and its imported runtime.

| Backbone | Prefill / continuation mode | Prefill ms | 32-step continuation ms | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: |
| GPT-2 eager | Full prefix | 6.02 | 210.23 | 408 |
| GPT-2 eager | Stream cache | 168.20 | 77.15 | 407 |
| GPT-2 eager | Parallel prefill + cache | 10.94 | 87.73 | 409 |
| GPT-2 SDPA | Full prefix | 7.95 | 295.71 | 409 |
| GPT-2 SDPA | Stream cache | 166.93 | 83.14 | 406 |
| GPT-2 SDPA | Parallel prefill + cache | 9.44 | 70.79 | 409 |
| Transformer-XL | Full prefix | 8.28 | 254.46 | 238 |
| Transformer-XL | Stream cache | 231.77 | 97.57 | 235 |
| Transformer-XL | Parallel prefill + cache | 12.75 | 82.02 | 237 |

For GPT-2 eager, the streamed cache reduced continuation time by a factor of 2.73. Its prompt prefill cost exceeded the continuation savings at this length. Parallel prefill plus cached continuation took about 99 ms across both phases. All 99 benchmark logit rows per configuration had matching greedy choices in both cached modes. Individual timings and cache bytes are in the benchmark reports. [GPT-2 eager](gpt2-eager/cpu-float32-p64-n32-b3.json) · [GPT-2 SDPA](gpt2-sdpa/cpu-float32-p64-n32-b3.json) · [Transformer-XL](txl-eager/cpu-float32-p64-n32-b3.json)

## Reproduction

Run from the repository root. Change the benchmark output directory for a new runtime or source revision.

```bash
uv sync --locked
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run python -m scripts.verify_untrained --length 257
uv run python -m scripts.verify_untrained --attention sdpa
uv run python -m scripts.verify_untrained --backbone txl
uv run python decode.py --untrained gpt2 --verify --prefill parallel
uv run python -m scripts.benchmark_phases --untrained gpt2 --attention eager \
  --prompt 64 --steps 32 --batch 3 --repeats 5 --output /tmp/hourglass-gpt2-eager
uv run pytest -q tests/test_backbones.py
```

The full CPU suite recorded 183 passes, five CUDA skips and one expected failure for the existing BF16 regression. The optimizer-step and checkpoint-reload tests cover GPT-2 eager, GPT-2 SDPA and Transformer-XL. A separate CPU smoke run trained the default GPT-2 toy model for one epoch on four sequences, wrote a checkpoint and verified greedy decoding after reload.

## GPU follow-up

The training CLI, verifier, phase benchmark and decoding CLI accept a device. The backbone tests include CUDA cases for training, reload and untrained parity. The repo lock selects CPU PyTorch. GPU execution requires a CUDA-enabled build. The intended follow-up target is an A6000 with driver 595.99.02 and CUDA 13.2 reported by NVIDIA-SMI. CUDA parity, performance and FlashAttention dispatch remain unmeasured. GPT-2 SDPA delegates kernel selection to PyTorch, and ragged cached attention uses an explicit key mask.
