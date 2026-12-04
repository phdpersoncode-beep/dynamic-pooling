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

## `feat/decode-batch-compaction` · local implementation

- 2026-12-04 · Based on verified GitHub main `d76164cea419177f15f089083a0217227f11056c`. Opt-in cached decoding retains live batch rows after EOS. [CLI example and scope](README.md#compact-finished-decode-requests) · [focused regressions](tests/test_batch_compaction.py).
- The four-prompt example returns first-EOS lengths 11, 21, 2, 13 in input order. Both streamed and parallel prefill produced the same output as full-prefix FP32. The streamed decoder processed three requests per prompt token, then 3 rows × 3 continuation calls, 2 × 2, and 1 × 8. Dense continuation used 4 × 13. The last output came directly from the previous logits.
- CPU observation on this fixture: AMD EPYC 9V74, one PyTorch thread, PyTorch 2.13.0+cpu, FP32, `overfit32.pt`, 7 prompt tokens, 20-token limit, 14 generated steps through the last EOS. In a fresh process per mode, after 2 warmups, medians of 11 calls (prefill / continuation / total) were 19.03 / 32.37 / 51.41 ms dense and 19.13 / 30.84 / 50.17 ms compact. Prefill includes initialization through the final prompt step. Continuation includes row gathering, padding and boundary output. Process peak RSS was 248.6 / 249.1 MiB respectively, including PyTorch and model loading.
- Reference session save/restore still operates on a fixed batch. Future continuous admission would need a policy for new requests, initialization of per-request state at admission, and handling different history lengths alongside existing cache rows.
- Verification: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked pytest -q -rsx` completed with 186 passed, 2 CUDA hardware skips and the existing backend-dependent CPU BF16 expected failure. The README example passed `--verify` with both prefill modes, and the single-prompt CLI smoke check passed.
- 2026-12-04 · Added the [cadm GPU handover](docs/cadm_gpu_handover.md), explicit training device/dataset selection, CUDA test cases, and a benchmark of the actual EOS-staggered decoder. CPU verification: 186 passed, seven CUDA hardware skips, one known BF16 expected failure. The three-request FP32 example matched full-prefix outputs with 39 dense versus 21 compact continuation rows. Live CUDA verification is pending on cadm.
