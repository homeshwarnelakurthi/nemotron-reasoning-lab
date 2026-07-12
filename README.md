# Nemotron Reasoning Lab

[![CI](https://github.com/homeshwarnelakurthi/nemotron-reasoning-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/homeshwarnelakurthi/nemotron-reasoning-lab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end pipeline for improving **structured reasoning** in
[NVIDIA Nemotron-3-Nano-30B](https://huggingface.co/nvidia) with lightweight
fine-tuning — inspired by the
[NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)
on Kaggle.

The benchmark family it targets: **rule-induction puzzles** — the model sees a
few input → output examples of a hidden transformation (bit manipulation,
polynomial rules, sequence rules), must induce the rule, and apply it to a new
instance, answering inside `\boxed{}`.

```
 synthetic puzzles      CoT SFT dataset        rank-32 LoRA           evaluation
┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐   ┌──────────────────┐
│ bitops          │   │ system/user/    │   │ TRL SFTTrainer  │   │ vLLM, greedy,    │
│ algebra         │ → │ assistant chat  │ → │ + PEFT          │ → │ boxed-answer     │
│ sequences       │   │ + gold CoT      │   │ attention-only  │   │ metric + package │
└─────────────────┘   └─────────────────┘   └─────────────────┘   └──────────────────┘
 puzzles/generate      data/build_sft        train/train_lora      eval/evaluate, package
```

## Why this design

- **Programmatic gold chain-of-thought.** Every puzzle generator also emits an
  *honest* step-by-step derivation (binary expansions for bit rules, finite
  differences for polynomials, difference tables for sequences). SFT on
  verified traces teaches the reasoning *procedure*, not just the answer.
- **Attention-only LoRA, rank 32.** Nemotron 3 Nano is a hybrid
  Mamba/Transformer MoE. vLLM's LoRA runtime (which serves the adapter at
  inference) applies adapters to attention projections only — so training
  targets `q/k/v/o_proj` exclusively. Adapting Mamba or expert modules would
  train weights the serving stack silently ignores.
- **Train the output contract.** Assistant targets always end with
  `The final answer is \boxed{...}`, matching exactly what the metric
  extracts under greedy decoding.
- **Metric parity.** The local evaluator mirrors the competition harness:
  temperature 0, `top_p` 1, 7680 new tokens, 8192 context, brace-aware
  `\boxed{}` extraction with phrase/last-number fallbacks, and relative
  numeric tolerance.
- **stdlib-only core.** Data generation, SFT building, answer extraction, and
  submission packaging have *zero* dependencies — they run anywhere, and CI
  tests them on every push. GPU deps are isolated behind extras.

## Quickstart

```bash
git clone https://github.com/homeshwarnelakurthi/nemotron-reasoning-lab
cd nemotron-reasoning-lab
pip install -e ".[dev]"          # core + tests (no GPU deps)
pytest -q                        # 16 tests

# 1. Generate a synthetic corpus (3 domains, deterministic by seed)
python -m nemotron_lab.puzzles.generate --n 3000 --seed 42 --out data/raw

# 2. Build the chat-formatted SFT dataset with gold CoT targets
python -m nemotron_lab.data.build_sft --traces data/raw/traces.jsonl --out data/sft
```

Training and evaluation need a GPU environment (`pip install -e ".[train]"`,
plus vLLM for fast eval):

```bash
# 3. LoRA fine-tune (config-driven)
python -m nemotron_lab.train.train_lora --config configs/lora_sft.yaml

# 4. Evaluate base vs. adapted model on the held-out split
python -m nemotron_lab.eval.evaluate --data data/raw/eval.csv --backend vllm
python -m nemotron_lab.eval.evaluate --data data/raw/eval.csv --backend vllm \
    --adapter outputs/lora_sft/adapter

# 5. Validate + package the adapter (checks adapter_config.json, rank <= 32)
python -m nemotron_lab.package --adapter outputs/lora_sft/adapter
```

Or run everything: `scripts/run_pipeline.sh` (bash) / `scripts/run_pipeline.ps1` (PowerShell).

## Example puzzle

> A hidden transformation converts an 8-bit unsigned integer (range 0-255)
> into another 8-bit unsigned integer. Every example below follows the same
> fixed rule.
>
> ```
> input: 152 -> output: 212
> input: 101 -> output: 87
> input: 78  -> output: 105
> input: 191 -> output: 224
> ```
>
> Determine the rule, then apply it to the new input.
> `input: 82 -> output: ?`

The hidden rule here is the binary **Gray code** `x ^ (x >> 1)`; the gold
trace verifies it against all four examples and derives `\boxed{123}`.

## Repository layout

```
src/nemotron_lab/
├── puzzles/            # generators: bitops, algebra, sequences (+ registry)
│   └── generate.py     # CLI → train.csv / eval.csv / traces.jsonl
├── data/build_sft.py   # CLI → chat-format JSONL with CoT + \boxed{} targets
├── train/train_lora.py # CLI → TRL SFTTrainer + PEFT, YAML-configured
├── eval/
│   ├── extract.py      # boxed-answer extraction + tolerant grading
│   └── evaluate.py     # CLI → vLLM / transformers backends, per-domain accuracy
└── package.py          # CLI → validated submission.zip
configs/lora_sft.yaml   # all hyperparameters in one place
tests/                  # metric + generator invariants (run in CI)
```

## Extending

Add a new puzzle domain in ~40 lines: create `src/nemotron_lab/puzzles/<domain>.py`,
decorate a `generate(rng, index) -> Puzzle` with `@register("<domain>")`
(returning a prompt, answer, **and** a gold reasoning trace), and import it in
`puzzles/__init__.py`. The corpus builder, SFT formatting, evaluation, and
tests pick it up automatically.

## License

[MIT](LICENSE)
