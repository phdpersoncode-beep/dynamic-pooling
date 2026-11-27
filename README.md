# Efficient Transformers with Dynamic Token Pooling

![grab-landing-page](https://github.com/PiotrNawrot/dynamic-pooling/blob/main/media/dynamic_pooling.gif)

[**Environment**](#environment) | [**Data**](#data) | [**Training**](#training) | [**Repository**](#repository) | [**Issues**](#issues) | [**Cite**](#cite)

Paper: [Efficient Transformers with Dynamic Token Pooling](https://arxiv.org/abs/2211.09761)

## Environment:

```
uv sync
```

## Three-level KV-cache experiment

This branch adds a toy three-level hierarchy with both full-prefix and
KV-cached inference. The implementation plan is in `docs/kv_cache_plan.md` and
the results are summarized in `docs/report.md`.
See [the independent PR #1 cache audit](docs/pr1_cache_audit.md) for fixes,
verification scope, remaining work, and interruption recovery instructions.

```bash
uv run python generator.py
uv run pytest
uv run python train_toy.py
uv run python demo_decode.py
uv run python benchmark.py
uv run python benchmark.py --dtype bfloat16   # halves weights and KV cache
```

New toy training uses Hugging Face GPT-2 blocks and writes `checkpoints/toy-gpt2.pt`.
Existing Transformer-XL checkpoints load from their original paths.
The untrained verifier constructs the selected backbone locally from a seed.

```bash
uv run python -m scripts.verify_untrained --length 257
uv run python decode.py --untrained gpt2 --prefill parallel --verify
```

The cache comparison, CPU timings, and GPU test coverage are described in the
[untrained inference results](docs/untrained_cpu/README.md).

The generated toy dataset is already checked in, so generation and training
can be skipped when only testing decoding or the cache.

## Data:

The original text8/wiki40b preprocessing assets are not part of this feature
branch. The new experiment uses the rule-based toy data from `generator.py`.

## Training:

- **Toy three-level model** (this branch): `uv run python train_toy.py`, which
  reads the checked-in dataset under `tokenizer_data/` — see the section above.

- **Original text8/wiki40b model**: `train.py` and `configs/` are preserved and
  still work, but the download and preprocessing scripts they depend on were
  removed with the other boundary predictors, so `data/text8` has to be
  supplied by hand (see the upstream repository). Training starts with a test
  that checks the autoregressive property of the model, and supports gradient
  accumulation, distributed training and half precision:
```
C=configs/whitespaces.yaml GPUS= bash scripts/run_exp.sh
```
    - C -> defines the path to the config 
    - GPUS -> defines the number of GPUs for distributed run, when not given then the training runs on a single GPU/CPU

## Repository:

Repository is a fork from: https://github.com/NVIDIA/DeepLearningExamples/tree/master/PyTorch/LanguageModeling/Transformer-XL

We decided to fork from the Nvidia implementation of Transformer XL, because Transformer XL is strong and established baseline in Language Modelling, and Nvidia code is well-optimised for the current hardware.

- ./configs/ 
    - Contains configs for the no-pooling baseline and whitespace boundaries.
- ./cleaners/
    - Implementation of preprocessing rules applied to raw `wiki40b` dataesets and `cc-100` dataset
- Boundaries:
    - Whitespace boundaries are extracted in `boundary_creator.py`, then supplied through the data loader.
    - The no-pooling baseline does not create boundaries.

## Issues:

In case of any questions or problems with the codebase feel free to raise a Github Issue or contact me directly at: piotr.nawrot@ed.ac.uk

## Cite:

```
@misc{nawrot2022dynamic,
      title={Efficient Transformers with Dynamic Token Pooling},
      author={Piotr Nawrot and Jan Chorowski and Adrian Łańcucki and Edoardo M. Ponti},
      year={2022},
      eprint={2211.09761},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```

## Review and next work

- [Open items](TODO.md)
- [Current task state and resume instructions](docs/WORK_STATE.md)
- [Testing and sequence formulation proposal — awaiting alignment](docs/testing_and_formulation_proposal.md)

## V2 validation

- [Exact trees, original sentinel pooling and KV-cache examples](docs/v2_trees_and_cache.md)
- [Results and numerical/learning limitations](docs/v2_results.md)
- [Open items](TODO.md) and [resume state](docs/WORK_STATE.md)

The naive full-prefix model remains the oracle. Expanded tests retain matching
greedy choices on the new FP32 corpus, but some logit differences exceed the old
bound; the earlier BF16 greedy mismatch remains open. See the results before
interpreting cache parity as a universal precision guarantee.

Inference usage and numerical limits: [docs/inference_precision.md](docs/inference_precision.md).

Latest measurements and remaining work: [inference progress](docs/inference_progress/README.md).
