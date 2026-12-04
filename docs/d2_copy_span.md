# D2 copy-span experiment

## Handoff and predeclared comparison · 2026-12-04

Branch `research/d2-copy-span` starts at GitHub main `d76164cea419177f15f089083a0217227f11056c`. Main contains the merges of PRs #1 and #2 (`0b1a262`, `b08719e`). The draft-PR notes in WORK_STATE and the November TASKS branch map describe earlier snapshots.

Seed-0 hierarchy replay on the corrected saved test fixtures was 0/16 exact at L2 and 0/16 at L3. The original naive rollout scored 18.75% and 25% of generated region tokens respectively. The L3 region includes its internal b1. Next command from the branch root after the runner is present:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python -m scripts.d2_copy_span replay
```

- Replay all archived final weights on their original train/test fixtures; compare the test exact counts to the historical journal. Use CPU FP32, eval mode, greedy full-prefix forwards, original tokenizer and model. Count first wrong positions starting at 1 in the original generated-region metric (final leaf continuation at L1, final leaf at L2, final parent including internal b1 at L3; exclude final b3/EOS).
- Train the existing hierarchy and seven-block flat model on the **same** schedule of examples for seeds 0, 1, 2. Use the corrected original identities (32 train / 16 validation / 16 test per task), 261 symbols with payload x0–x15. Make two versions of each identity. L1 has 2 or 3 copies after the initial symbol in each leaf. L2/L3 use 2 or 3 payloads per source leaf, leaving distractors and the first two source symbols unchanged. L3 thus has 5 or 7 scored positions. Keep source identities disjoint and assert train vocabulary covers held-out symbols for each span.
- Alternate homogeneous span batches, 16 samples with replacement from the original training IDs. Use Adam at 0.003, global gradient norm clip 1, whole-sequence next-token loss, zero dropout, and the original 16-wide models. Evaluate after 50 and 200 updates. Both spans are trained. No validation tuning. Measure training wall time and per-batch forward transformer-block MAC estimates apart from update counts. Bound to 18 short CPU fits (3,600 updates).
- Compare train and held-out exact counts plus first-error histograms. At L2/L3 also score the first 16 training sources with the 16 test distractors and the 16 test sources with the first 16 training distractors (in fixture order). Use the same source cohorts with their original distractors as paired baselines. A fall on familiar sources after swapping distractors tests whether reproduction requires their original contexts. Test-source performance with familiar distractors tests whether distractor familiarity alone rescues recall. These crossings can change source/distractor relationships and cannot identify an internal circuit.
- Report counts per seed and pooled counts with repeated test identities identified. An early first error distinguishes failure to initiate recall from failure after a correct prefix. Compare train versus held-out behavior before attributing a difference to pooling. Treat L1 as a local-repeat reference: its stopping length has no advance cue.

No production model, grouping, cache or numerical settings are part of this branch's changes.

### Follow-up declared after the matched run

At 200 updates L2/L3 exact copies occurred more often on original training pairs than on crossed pairs. To check whether this extends to the original fixed-span D1 study, score its archived checkpoints on the same paired swaps. For the held-out source with a training distractor, also count exact predictions of the *training source originally paired to that distractor*. This alternative target has the same layout and is distinct from the requested held-out source. Treat these as descriptive post-hoc measurements on the same identities.
