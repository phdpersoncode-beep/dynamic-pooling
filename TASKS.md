# TASKS.md

## Branch and PR task log

See [AGENTS.md](AGENTS.md) for the research goals, model contract, and verification
commands. Start a section when branch work begins, link its PR once opened, and
append dated entries for decisions, results, and blockers. Check an item once its
acceptance evidence is recorded. Keep failed checks and their reproduction links
in the log when later runs produce a different outcome.

### Branch map as of 2026-11-22

| Branch | Head | Base and status |
| --- | --- | --- |
| `main` | `1e6f360` | GitHub default. Original dynamic-token-pooling research baseline. |
| `feat/first-kv-cache` | `dafb96d` | Based on `main`. Open draft [PR #1](https://github.com/phdpersoncode-beep/dynamic-pooling/pull/1). |
| `review/pr1-cache-correctness` | `29bc361` | Based on `feat/first-kv-cache`. Open draft [PR #2](https://github.com/phdpersoncode-beep/dynamic-pooling/pull/2). Latest implementation and experiment evidence. |
| `debug/fp32-cache-numerics` | `c4ed9a2` | Branched from review commit `232f2f5`. Its head is an ancestor of PR #2's head. |
| `work` | `1e6f360` | Local checkout at the `main` commit. Contains these editable documentation drafts. |

### Template for a new branch or PR

```markdown
## `<branch>` · <PR link or pending>

- Base branch and starting commit
- Scope and acceptance checks
  - [ ] <check and evidence link>
- YYYY-MM-DD · <decision, result or blocker> · <commit, command or artifact>
- Next action and any dependency
```

## `work` · CPU backbone migration

Base `d76164c`. Local implementation on 2026-11-27.

- [x] G1. Canonical v2 payload spellings and tree round trips. Ordered payload symbols and declarative close levels persist in tokenizer and dataset metadata. Both decoders use the same table and causal callback.
- [x] G2. Seeded, untrained comparisons of logits, stack activations, real per-layer K/V slots, pending groups and greedy generation. Retained separate prefill and continuation measurements under identical workloads.
- [x] G3 CPU. Hugging Face GPT-2 eager and SDPA run across all seven stacks. New toy training selects GPT-2. The Transformer-XL path continues to load existing checkpoints. Both backbones have device-parameterized training, reload and inference tests.
- [ ] G3 GPU execution. Pending the requested A6000 follow-up with driver 595.99.02 and reported CUDA 13.2.

[Commands, numerical limits and measurements](docs/untrained_cpu/README.md).

## `work` · Custom vocabulary in structured trees

Base `b49b5e1`. Local implementation on 2026-11-30.

- [x] Parse, validate and serialize three-level trees with the tokenizer's declared delimiters and stateful rules. Stored token streams preserve aliases. Tree serialization chooses the lowest-ID declared closer for each level unless the caller specifies one.
- [x] Validate structured examples with their saved tokenizer. Loaded all 36 historical datasets (612 examples) from `docs/v2_learning` and `docs/v2_learning_final`.
- [x] Verified the punctuation example's seven GPT-2 stack lengths and compared untrained FP32 cached state, logits and greedy tokens against full-prefix CPU inference on two uneven trees. The regression lives in `tests/test_tree_vocabulary.py`. Full CPU suite: 187 passed, five CUDA skips and the retained BF16 expected failure.

[Custom tree API and example](docs/untrained_cpu/README.md#boundary-dsl).

## `work` · Character boundary experiment

Base `1d7d211`. Local CPU experiment on 2026-11-30.

- [x] Tested one token per Unicode code point with whitespace at L1, comma at L2 and period at L3 using the existing declarative table. Covered vocabulary reload, exact character decoding, canonical tree serialization, adjacent closes and an unfinished suffix at EOS.
- [x] Measured all seven GPT-2 stack lengths and checked untrained FP32 cached inference against full prefixes on three uneven texts. All 63 active greedy choices matched. Full CPU suite recorded 190 passes, five CUDA skips and the retained BF16 expected failure.

[Examples, measurements and reproduction](docs/untrained_cpu/README.md#l0-characters-l1-whitespace-l2-comma-l3-period).
