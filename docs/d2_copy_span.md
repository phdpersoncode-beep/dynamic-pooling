# D2 copy-span experiment

## Finding

Both archived models usually lose the first requested payload on held-out L2/L3 sources. Even when a source stays fixed, changing its distractor can destroy an otherwise successful copy. Together with the train/test gap, this points to learning specific source–context combinations in the small training set. Long-span L3 also fits the training examples poorly at this budget. These are distinct obstacles to generalization.

### Replay of the original checkpoints

Each test cell pools the same 16 identities over three model seeds (48 predictions). The training denominator is 32 identities × 3 (96 predictions). Error counts give the first wrong generated token in order from position 1. Exactly copied examples have no first error.

| Task | Model | Exact train /96 | Exact test /48 | Test first errors by position |
|---|---|---:|---:|---|
| L1 | hierarchy | 96 | 44 | 4, 0, 0 |
| L1 | flat | 96 | 42 | 6, 0, 0 |
| L2 | hierarchy | 72 | 1 | 33, 14 |
| L2 | flat | 87 | 1 | 36, 11 |
| L3 | hierarchy | 36 | 0 | 39, 7, 0, 2, 0 |
| L3 | flat | 70 | 0 | 42, 3, 0, 3, 0 |

All 18 weight hashes and all 18 test exact scores matched the final D1 journal. On the first held-out L2 fixture (data seed 53), hierarchy seed 0 saw `SOS x6 x14 b1 x15 x11 b1` and generated `x4 x15` for `x6 x14`. On the first L3 fixture (data seed 48) it generated `x12 x0 b1 x1 x5` for `x10 x4 b1 x9 x6`. The internal boundary was correct even though recall failed immediately. [Per-seed replay](d2_copy_span/replay.csv)

### Matched mixed-span training

After 50 updates neither model copied a single complete L2/L3 training or test region at either span. At 200 updates each row below evaluates a model trained on **both** spans. Span counts repeat tokens after the first symbol at L1, and source payloads per leaf at L2/L3. L3 error position 3 (span 2) or 4 (span 3) is the internal b1. Results at 50 and 200 updates, including seed-level error histograms, are in the [score file](d2_copy_span/train.csv).

| Level | Span | Model | Exact train /96 | Exact test /48 | Test first errors by position |
|---|---:|---|---:|---:|---|
| L1 | 2 | hierarchy | 96 | 38 | 5, 5 |
| L1 | 2 | flat | 96 | 39 | 7, 2 |
| L1 | 3 | hierarchy | 89 | 22 | 6, 2, 18 |
| L1 | 3 | flat | 96 | 36 | 5, 0, 7 |
| L2 | 2 | hierarchy | 51 | 0 | 39, 9 |
| L2 | 2 | flat | 59 | 1 | 34, 13 |
| L2 | 3 | hierarchy | 17 | 0 | 38, 9, 1 |
| L2 | 3 | flat | 28 | 0 | 34, 14, 0 |
| L3 | 2 | hierarchy | 10 | 0 | 38, 10, 0, 0, 0 |
| L3 | 2 | flat | 18 | 0 | 42, 6, 0, 0, 0 |
| L3 | 3 | hierarchy | 0 | 0 | 37, 9, 2, 0, 0, 0, 0 |
| L3 | 3 | flat | 2 | 0 | 41, 7, 0, 0, 0, 0, 0 |

Local repetition remains substantially easier. At L1 span 3, the hierarchy made 18 of its 26 first errors at the final repetition. At L2/L3, errors mostly occur before even one correct payload. Generative error accumulation later in the region cannot account for those first-token misses. Longer spans reduce exact fit on training pairs for both architectures. Extending a leaf also changes prompt length, recall distance and target content. Moreover, mixed training gives each span only 100 of the 200 batches. The change from D1 does not isolate an effect of length variation alone.

### Same source, different distractor

Each cell shows exact counts out of 48 for hierarchy / flat. Each column uses the same cohort of 16 sources for both models and all seeds. Columns 1 and 2 use the first 16 training sources, columns 3 and 4 use the original held-out sources. The swaps pair examples by fixture index. Every paired distractor changed. One of 16 L2 test distractors also appeared somewhere in training, compared with zero at L3.

| Study | Level/span | Train source, own distractor | Train source, test distractor | Test source, own distractor | Test source, train distractor |
|---|---|---:|---:|---:|---:|
| Original weights (post-hoc) | L2/2 | 39 / 42 | 18 / 15 | 1 / 1 | 2 / 0 |
| Original weights (post-hoc) | L3/2 | 19 / 37 | 0 / 1 | 0 / 0 | 0 / 0 |
| Mixed training | L2/2 | 28 / 31 | 14 / 13 | 0 / 1 | 4 / 0 |
| Mixed training | L2/3 | 10 / 11 | 0 / 2 | 0 / 0 | 1 / 0 |
| Mixed training | L3/2 | 6 / 10 | 1 / 0 | 0 / 0 | 0 / 0 |
| Mixed training | L3/3 | 0 / 2 | 0 / 0 | 0 / 0 | 0 / 0 |

The strongest original case is L3 flat. With source and target held fixed, changing the distractor reduced exact copies from 37 to 1. Familiar distractors rarely rescued held-out sources. We also checked whether those distractors elicited the *training answer* originally paired with them. For original L2 hierarchy / flat, those alternative answers occurred 4 / 5 times after swapping, versus 4 / 1 with the original test distractors. At L3 the counts were 0 / 1 versus 0 / 0. Exact retrieval of the distractor's training partner accounts for few outputs. [Archived-swap scores](d2_copy_span/archive-swap.csv)

### Compute and scope

Each fit used 3,200 example presentations. Table entries are **per 200-update fit**. Times average the three seeds and include batch selection, forward/backward, gradient clipping and Adam. End-to-end training-matrix wall time including all evaluations was 44.84 s on a single CPU compute thread (AMD EPYC 9V74, PyTorch 2.13.0+cpu, MKLDNN enabled, Python 3.10.22). Same-task hierarchy/flat pairs have identical batch schedules and target-token counts.

| Task | Target tokens | Estimated forward block MMACs, hierarchy / flat | Measured training seconds, hierarchy / flat |
|---|---:|---:|---:|
| L1 | 32,000 | 259.7 / 588.5 | 2.08 / 2.00 |
| L2 | 35,200 | 294.9 / 655.2 | 2.16 / 2.02 |
| L3 | 67,200 | 591.5 / 1,402.8 | 2.31 / 2.31 |

Active parameters were 26,261 hierarchy and 26,117 flat. The existing seven-block estimate sums projection/feed-forward and attention MACs at measured stack lengths. It excludes backward, optimizer, pooling, normalization, output head, and memory traffic. These fits match updates and data, with different arithmetic work. Timing is an observation from this CPU. [Per-fit budget and schedule hashes](d2_copy_span/budget.csv) · [Runtime and dataset fingerprints](d2_copy_span/train-run.json)

### Research decision

Start with L2 span 2. On the fixed train/test source split, randomize the distractor on each training presentation using the existing payload vocabulary. Pair a fixed-distractor control with the same optimizer, sampler, token counts and seeds. Evaluate original pairs, swapped distractors and unseen sources separately. If randomizing distractors improves familiar-source robustness but held-out exact copying stays low, increase distinct training motifs at a predeclared update budget while holding evaluation identities fixed. Establish that the flat control generalizes before using coarse-level ablations to investigate hierarchy-specific mechanisms. At the observed floor, a hierarchy-specific cause, a particular pooling failure, or sufficiency of more updates alone remains unresolved.

## Reproduce

From this branch's root, use a fresh output directory for each independent run. The CLI writes score CSVs and runtime metadata. Larger outputs and new weights are unnecessary.

```sh
uv sync --locked
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked python -m scripts.d2_copy_span replay
uv run --locked python -m scripts.d2_copy_span train
uv run --locked python -m scripts.d2_copy_span archive-swap
uv run --locked pytest -q
uv run --locked python decode.py --prompt 'SOS x1 b1 x2 b2 x3 b3' --verify
```

Default output is `experiments/d2-copy-span`; use `--output /tmp/d2-fresh` to select a directory. Repeating a mode replaces its CSVs. The replay and training results above were collected at `47cd990b65dd89d4fb894228c7f2d668511fbccb`. The archived swap was collected at `0c82ce8`; its additional scoring path reproduces the original replay CSV byte for byte in replay mode. For the Cloud environment, the commands used `UV_CACHE_DIR=/tmp/d2-uv-cache UV_PYTHON_INSTALL_DIR=/tmp/d2-python` and the repository-pinned Python 3.10 for the recorded matrix. The initial two-checkpoint smoke replay also ran with the locked PyTorch build on system Python 3.13.5.

Final verification on the code used for the archived swap: `uv run --locked pytest -q -rsx` reported 177 passed, two CUDA skips (no hardware), and the existing BF16 expected failure. The separate decode CLI smoke check reported `naive_cached_tokens_match: true`. All first-error histograms plus exact counts sum to their denominators, and all 18 paired budget records agree on sampler hash and target-token count. The learning scores themselves all use naive FP32. [Replay runtime](d2_copy_span/replay-run.json) · [Swap runtime](d2_copy_span/archive-swap-run.json)

## Handoff and predeclared comparison · 2026-12-04

Branch `research/d2-copy-span` starts at GitHub main `d76164cea419177f15f089083a0217227f11056c`. Main contains the merges of PRs #1 and #2 (`0b1a262`, `b08719e`). The draft-PR notes in WORK_STATE and the November TASKS branch map describe earlier snapshots.

Seed-0 hierarchy replay on the corrected saved test fixtures was 0/16 exact at L2 and 0/16 at L3. The original naive rollout scored 18.75% and 25% of generated region tokens respectively. The L3 region includes its internal b1. Quick replay from the branch root:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python -m scripts.d2_copy_span replay
```

- Replay all archived final weights on their original train/test fixtures; compare the test exact counts to the historical journal. Use CPU FP32, eval mode, greedy full-prefix forwards, original tokenizer and model. Count first wrong positions starting at 1 in the original generated-region metric (final leaf continuation at L1, final leaf at L2, final parent including internal b1 at L3; exclude final b3/EOS).
- Train the existing hierarchy and seven-block flat model on the **same** schedule of examples for seeds 0, 1, 2. Use the corrected original identities (32 train / 16 validation / 16 test per task), 261 symbols with payload x0–x15. Make two versions of each identity. L1 has 2 or 3 copies after the initial symbol in each leaf. L2/L3 use 2 or 3 payloads per source leaf, leaving distractors and the first two source symbols unchanged. L3 thus has 5 or 7 scored positions. Keep source identities disjoint and assert train vocabulary covers held-out symbols for each span.
- Alternate homogeneous span batches, 16 samples with replacement from the original training IDs. Use Adam at 0.003, global gradient norm clip 1, whole-sequence next-token loss, zero dropout, and the original 16-wide models. Evaluate after 50 and 200 updates. Both spans are trained. No validation tuning. Measure training wall time and per-batch forward transformer-block MAC estimates apart from update counts. Bound to 18 short CPU fits (3,600 updates).
- Compare train and held-out exact counts plus first-error histograms. At L2/L3 also score the first 16 training sources with the 16 test distractors and the 16 test sources with the first 16 training distractors (in fixture order). Use the same source cohorts with their original distractors as paired baselines. A fall on familiar sources after swapping distractors tests whether reproduction requires their original contexts. Test-source performance with familiar distractors tests whether distractor familiarity alone rescues recall. These crossings can change source/distractor relationships and cannot identify an internal circuit.
- Report counts per seed and pooled counts with repeated test identities identified. An early first error distinguishes failure to initiate recall from failure after a correct prefix. Compare train versus held-out behavior before attributing a difference to pooling. Treat L1 as a local-repeat reference: the first leaf has no advance length cue, while its observed length provides a cue for the final leaf.

No production model, grouping, cache or numerical settings are part of this branch's changes.

### Follow-up declared after the matched run

At 200 updates L2/L3 exact copies occurred more often on original training pairs than on crossed pairs. To check whether this extends to the original fixed-span D1 study, score its archived checkpoints on the same paired swaps. For the held-out source with a training distractor, also count exact predictions of the *training source originally paired to that distractor*. This alternative target has the same layout and is distinct from the requested held-out source. Treat these as descriptive post-hoc measurements on the same identities.
