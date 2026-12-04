# cadm handover · GPU training, KV cache and EOS batch compaction

Use Bash on Ubuntu, in one shell, on one allocated RTX A6000. The four acceptance checks are a live CUDA backward pass, falling training loss with a separately scored test split, real CUDA cache/compaction tests, and matched full-prefix/dense/compact measurements. Start with the shipped `overfit32.pt` for inference: it produces staggered EOS on known prompts. Use your new checkpoint for a second independent run.

## 1. Isolate the checkout, GPU and Python environment

From the parent directory of your choice, use a fresh clone. All new data, weights and logs go in an ignored, unique run directory. Keep the shell variables for subsequent sections.

```bash
set -euo pipefail
git clone --single-branch --branch feat/decode-batch-compaction \
  https://github.com/phdpersoncode-beep/dynamic-pooling.git dynamic-pooling-cadm
cd dynamic-pooling-cadm
mkdir -p experiments
RUN=$(mktemp -d "$PWD/experiments/cadm.XXXXXXXX")
export RUN
git rev-parse HEAD | tee "$RUN/commit.txt"
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.used,memory.total --format=csv | tee "$RUN/gpus.txt"
```

Use the GPU assigned to you. The following picks physical GPU 0 for a direct login, or keeps the first device in the scheduler's existing visibility list. Within Python that GPU is `cuda:0`. Leave the second A6000 free.

```bash
assigned_gpus=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES="${assigned_gpus%%,*}"
export DEVICE=cuda:0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
uv --version | tee "$RUN/uv.txt"
uv venv --no-project --python 3.10 "$RUN/venv"
PY="$RUN/venv/bin/python"
uv pip install --no-config --python "$PY" --torch-backend auto -r pyproject.toml 'torch==2.13.0'
uv pip freeze --python "$PY" > "$RUN/packages.txt"
"$PY" - <<'PY'
import os, torch
print("visible", os.environ["CUDA_VISIBLE_DEVICES"], "torch", torch.__version__, "wheel CUDA", torch.version.cuda)
assert torch.version.cuda and torch.cuda.is_available() and torch.cuda.device_count() == 1
d = torch.device("cuda:0")
print(torch.cuda.get_device_name(d), torch.cuda.get_device_capability(d), torch.cuda.get_arch_list())
x = torch.ones(16, 16, device=d, requires_grad=True)
(x @ x).sum().backward()
torch.cuda.synchronize(d)
assert x.grad.is_cuda and (x.grad == 32).all().item()
PY
"$PY" -m scripts.runtime_info > "$RUN/runtime.json"
```

The project lock and index select CPU PyTorch. The legacy `requirements.txt` pins an older CUDA stack. Keep the GPU venv separate and invoke its interpreter for every command below. Plain `uv run` or `uv sync --locked` selects the project environment. If automatic selection cannot resolve 2.13.0 or the live check fails, compare the driver with the official wheel options. For a driver supporting CUDA 13.0, the explicit install is `uv pip install --no-config --python "$PY" --torch-backend cu130 -r pyproject.toml 'torch==2.13.0+cu130'`. Repeat the sanity check and freeze. A successful wheel install alone does not exercise the device. [uv backend selection](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection) · [PyTorch wheel index](https://download.pytorch.org/whl/cu130/torch/) · [PyTorch installation selector](https://pytorch.org/get-started/locally/)

## 2. Generate independent toy splits

Start with 512 training sequences and 128 each for validation and test. The three seeds select independent draws at the same length and boundary probabilities. The generator creates a timestamped child containing `data.pt` and `meta.json`. Separate split roots prevent timestamp collisions. Use a new run directory when regenerating.

```bash
for spec in 'train 512 101' 'validation 128 102' 'test 128 103'; do
  read -r split count seed <<< "$spec"
  "$PY" generator.py --n "$count" --seq-len 64 --seed "$seed" \
    --p1 0.20 --p2 0.08 --p3 0.03 --out-root "$RUN/data/$split"
done
train_files=("$RUN"/data/train/*/data.pt)
[[ ${#train_files[@]} == 1 && -f "${train_files[0]}" ]]
TRAIN_DIR=$(dirname "${train_files[0]}")
sha256sum "$RUN"/data/*/*/{meta.json,data.pt} > "$RUN/data.sha256"
```

## 3. Train and score new checkpoints

First memorize one training sequence. Each epoch below is one Adam update. Check that the log names `cuda:0`, the intended dataset, and that loss falls substantially from the initial value. Then run four epochs on the full training split (128 updates at accumulation 16). This trainer processes one sequence at a time, accumulates gradients and keeps the selected split in device memory. Its checkpoint supports inference; it does not save optimizer state for exact training restart.

```bash
"$PY" train_toy.py --device "$DEVICE" --dataset "$TRAIN_DIR" --subset 1 \
  --epochs 40 --accum 1 --lr 0.001 --seed 7 \
  --ckpt "$RUN/weights/overfit.pt" --fig "$RUN/overfit.png" | tee "$RUN/overfit.log"
"$PY" train_toy.py --device "$DEVICE" --dataset "$TRAIN_DIR" \
  --epochs 4 --accum 16 --lr 0.0003 --seed 7 \
  --ckpt "$RUN/weights/general.pt" --fig "$RUN/general.png" | tee "$RUN/general.log"
sha256sum "$RUN"/weights/*.pt > "$RUN/weights.sha256"
```

Score the checkpoint on independent examples. Report mean next-token negative log likelihood (nats) and token accuracy. Use validation for budget choices; consult test after choosing the run. These random body tokens have little predictable structure. For this generator configuration and length, the reference mean loss floor is about 4.64 nats. A small training loss on the overfit sample demonstrates memorization. D2 copying needs a structured task.

```bash
"$PY" - <<'PY' | tee "$RUN/heldout.txt"
import os
from pathlib import Path
import torch
from generator import load_dataset
from inference import load_trained
run = Path(os.environ['RUN'])
device = torch.device(os.environ['DEVICE'])
model, tok, _ = load_trained(run/'weights/general.pt', device=device)
with torch.inference_mode():
    for split in ('validation', 'test'):
        path, = (run/'data'/split).glob('*/data.pt')
        tokens, *events = load_dataset(path.parent)
        loss_sum = correct = count = 0
        for start in range(0, len(tokens), 8):
            data, *closes = [x[start:start+8].T.contiguous().to(device) for x in (tokens, *events)]
            logits, loss = model(data[:-1], *(c[:-1] for c in closes), target=data[1:])
            loss_sum += loss.sum().item()
            correct += (logits.argmax(-1) == data[1:]).sum().item()
            count += loss.numel()
        print(split, count, 'targets, NLL', loss_sum/count, 'token accuracy', correct/count)
PY
```

**Optional matched copying control.** The random-data trainer has one hierarchy architecture. For a learning comparison, this short L2 run uses the existing v2 hierarchy and seven-block flat control, the same 32/16/16 disjoint motif splits, seen vocabulary, 200 Adam updates, gradient clipping and identical batch IDs. It reports held-out exact final-copy accuracy with naive greedy generation. Equal updates do not equalize FLOPs. Use fresh model seeds before drawing a research conclusion. The v2 runner's full matrix and saved checkpoints are CPU-oriented; the snippet moves both comparison models and batches explicitly.

```bash
"$PY" - <<'PY' | tee "$RUN/l2-control.txt"
import os, torch
from scripts.run_v2_learning import build, splits, tensors
from tokenizer import Tokenizer
tok, data = Tokenizer(), splits('l2_copy')
device = os.environ['DEVICE']
train, closes = tensors(data['train'], tok)
train, closes = train.to(device), [c.to(device) for c in closes]
gold, _ = tensors(data['test'], tok)
gold = gold.to(device)
start = data['test'][0]['roles'].index('copy')
schedule = torch.randint(32, (200, 16), generator=torch.Generator().manual_seed(107))
for kind in ('hierarchy', 'flat'):
    model = build(kind, 7).to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    for ids in schedule.to(device):
        opt.zero_grad()
        _, loss = model(train[:-1, ids], *(c[:-1, ids] for c in closes), target=train[1:, ids])
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    model.eval()
    with torch.inference_mode():
        prefix = gold[:start]
        for _ in range(start, len(gold)-2):
            logits = model(prefix, *tok.group_sequence(prefix, sequence_dim=0))
            prefix = torch.cat((prefix, logits[-1].argmax(-1)[None]))
        print(kind, 'exact copies', int((prefix[start:] == gold[start:-2]).all(0).sum()), '/', gold.size(1))
PY
```

Increase the train count or epochs after the smoke run and record effective updates. Keep split seeds, validation/test fixtures and checkpoint names explicit. If testing length extrapolation, create another labeled split. Increase sequence length and then batch width separately; full-prefix attention grows quadratically with length.

## 4. Run tests on the GPU

```bash
"$PY" -m pytest -v -rsx tests/test_decode_runtime.py tests/test_batch_compaction.py -k cuda | tee "$RUN/cuda-tests.txt"
"$PY" -m pytest -q -rsx | tee "$RUN/full-suite.txt"
```

Expect **seven selected CUDA cases to pass** in the first command. Check the case IDs and the summary; a skip-only invocation can exit zero. Most full-suite tests still run on CPU. The CUDA cases exercise both prefill modes, mixed stopping times with and without EOS in the prompt, output order, actual model batch widths, and per-layer real K/V, masks, open pooling state and survivor logits against dense state and full-prefix forward. At each staggered continuation step the FP32 test compares both cached paths’ survivor logits against the same full-prefix histories at the historical threshold. A failure identifies mode, prefix length, survivor mask, error and threshold. The separate cache-state test uses FP64 and its original tolerance. Stateful grouping and fixed-batch CPU reference snapshot/restore are covered in the full suite. A known backend-dependent CPU BF16 test can XFAIL or XPASS. A new FP32 failure warrants investigation.

## 5. Verify and time real greedy generation

Use this fixed three-request workload with one checkpoint for all paths. The reference fixture produces first-EOS lengths 11, 21 and 13 (prompt length 7). For 13 continuation forwards, dense widths are 3 throughout (39 row evaluations); compact widths are 3 × 3 calls, 2 × 2 and 1 × 8 (21 evaluations). Verify the observed device results. The CLI retains prompt order and EOS-padded full output. The last emitted token needs no additional model call.

```bash
P=(--prompt 'SOS b2 b1 b2 x178 x170 x198'
   --prompt 'SOS x95 x47 x22 x53 b2 x212'
   --prompt 'SOS x122 x243 x97 x141 b1 x214')
CKPT=checkpoints/overfit32.pt
for pre in stream parallel; do
  "$PY" decode.py --checkpoint "$CKPT" --device "$DEVICE" --dtype float32 \
    "${P[@]}" --max-new-tokens 20 --prefill "$pre" --compact-finished --verify \
    > "$RUN/cli-$pre.json"
done

greedy_bench() {
  local ckpt=$1 label=$2 dtype=$3 mode pre failed=0
  for mode in naive dense compact; do
    for pre in stream parallel; do
      if [[ $mode == naive && $pre == parallel ]]; then continue; fi
      "$PY" -m scripts.benchmark_compaction --checkpoint "$ckpt" --device "$DEVICE" \
        --dtype "$dtype" --mode "$mode" --prefill "$pre" --steps 20 --repeats 5 "${P[@]}" \
        > "$RUN/$label-$dtype-$mode-$pre.json" || failed=1
    done
  done
  return "$failed"
}
greedy_bench "$CKPT" fixture float32
greedy_bench "$RUN/weights/general.pt" trained float32
```

Each invocation uses a fresh process and one warmup. The helper synchronizes the device at phase boundaries. Prefill ends when the last prompt logits and any continuation cache are ready. Decode includes selecting tokens, shrinking rows, and assembling outputs. `trials` records actual input widths on every continuation call and per-phase peak CUDA **allocated** and **reserved** bytes. Peaks include the resident model, and reserved memory includes allocator reuse after warmup. For naive decoding each row recomputes a growing prefix. A row count measures active requests, not FLOPs. Confirm all paths saw the same weights and returned the same histories:

```bash
"$PY" - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['RUN'])
for label in ('fixture', 'trained'):
    paths = sorted(root.glob(f'{label}-float32-*.json'))
    assert len(paths) == 5
    ref = json.loads((root/f'{label}-float32-naive-stream.json').read_text())
    for path in paths:
        r = json.loads(path.read_text())
        assert r['matches_full_prefix'] and r['checkpoint_sha256'] == ref['checkpoint_sha256']
        assert r['tokens'] == ref['tokens'] and r['eos_lengths'] == ref['eos_lengths']
        widths = r['trials'][0]['decode_rows']
        print(path.name, 'prefill/decode ms', r['median_prefill_ms'], r['median_decode_ms'],
              'row evaluations', sum(widths), 'widths', widths,
              'peak decode bytes', r['trials'][0]['decode_peak_bytes'])
        if label == 'fixture':
            assert r['eos_lengths'] == [11, 21, 13]
            assert sum(widths) == (21 if r['settings']['mode'] == 'compact' else 39)
PY
```

Newly trained weights may emit no early EOS. Report that observed workload; the shipped fixture supplies the positive compaction check. Add `--prompt 'SOS EOS x9 b1 x7 b3 x0'` to the CLI to exercise a request already finished inside its prompt. Dense cached decoding then falls back to streamed prefill even when parallel was requested. The timed fixture above gives each cached path the requested prefill mode.

## 6. Inspect numeric parity and scale gradually

Use the existing phase benchmark for matched **teacher-forced** logits at every continuation position on mixed b1/b2/b3 inputs. It runs independent naive, dense-stream and dense-parallel workers and synchronizes CUDA. It does not retire requests; the preceding greedy benchmark measures that behavior.

```bash
"$PY" -m scripts.benchmark_phases --device "$DEVICE" --checkpoint "$CKPT" --dtype float32 \
  --prompt 32 --steps 8 --batch 3 --repeats 3 --output "$RUN/phases-fp32"
"$PY" - <<'PY'
from pathlib import Path
import json, os
p, = (Path(os.environ['RUN'])/'phases-fp32').glob('*.json')
r = json.loads(p.read_text())
for key in ('parity', 'prefilled_parity'):
    v = r[key]
    print(key, v)
    assert v['greedy_mismatches'] == 0
    if not v['within_historical_threshold']:
        print('Retain and investigate this logit threshold violation.')
PY
```

Read maximum absolute error, historical threshold, greedy mismatches and minimum naive top-two margin separately. A matching argmax can coexist with a threshold violation. On a mismatch preserve the JSON (including exact tokens and checkpoint hash), dtype, driver and run commit. Locate the first divergent request and position in the greedy traces, truncate to its common prefix, and rerun `decode.py --verify --max-new-tokens 1` on that prefix. Inspect the CUDA survivor-state test for K/V, real-slot, count and pending-sum discrepancies. Keep the original tolerances. For the next size use prompt 64, steps 16, batch 4 and a fresh output directory. Increase one dimension per comparison.

**Optional BF16 experiment after FP32.** Keep separate logs. These commands compare BF16 reference and cache at identical precision. A greedy mismatch or historical threshold violation is a result to retain. A CPU BF16 counterexample and historical FP32 violations are described in [the precision notes](inference_precision.md).

```bash
if "$PY" -c 'import torch; raise SystemExit(0 if torch.cuda.is_bf16_supported() else 1)'; then
  greedy_bench "$CKPT" fixture bfloat16 || echo 'BF16 greedy mismatch or execution error; inspect the report and stderr.'
  "$PY" -m scripts.benchmark_phases --device "$DEVICE" --checkpoint "$CKPT" --dtype bfloat16 \
    --prompt 32 --steps 8 --batch 3 --repeats 3 --output "$RUN/phases-bf16" \
    || echo 'Inspect the BF16 phase report and stderr.'
fi
```

Batch compaction gathers surviving request rows, including K/V and per-request grouping state. Existing time capacity and coarse-slot padding stay with each survivor. Allocator-reserved memory can stay high. The API accepts one fixed initial batch; new-request admission, slot reuse across requests and continuous batching remain future work. Compare cadm timings only after parity on that device.

**Handover validation.** On the CPU preparation host, the full suite reported **186 passed, seven CUDA hardware skips and one known BF16 expected failure**. We generated the 512/128/128 seeded splits, ran the 40-update overfit example and a shortened general-training smoke (16 sequences, two epochs), scored both held-out splits, and ran the paired L2 control. The FP32 reference, dense and compact outputs agreed for the shipped and smoke-trained checkpoints across both cache prefill modes. On the shipped three-request fixture, compact decoding consumed 21 continuation rows versus 39 dense. The CUDA 13.0 wheel resolved in a uv dry run. **GPU setup, training, tests, timings and memory measurements have not been run on cadm.**
