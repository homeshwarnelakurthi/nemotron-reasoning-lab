"""CLI: evaluate a (optionally LoRA-adapted) model on a puzzle CSV.

Generation settings default to the competition harness: greedy decoding
(temperature 0, top_p 1), 7680 new tokens, 8192 context. Two backends:

- ``vllm``          fast batched inference, supports ``--adapter`` via
                    vLLM's LoRA runtime (rank <= 32).
- ``transformers``  slow sequential fallback, merges the adapter with PEFT.

Usage:
    python -m nemotron_lab.eval.evaluate --data data/raw/eval.csv \
        --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B \
        --adapter outputs/lora --backend vllm
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

from nemotron_lab.data.build_sft import SYSTEM_PROMPT
from nemotron_lab.eval.extract import extract_answer, is_correct


def _conversations(prompts: List[str]) -> List[list]:
    return [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": p},
        ]
        for p in prompts
    ]


def generate_vllm(
    model: str,
    adapter: Optional[str],
    prompts: List[str],
    max_tokens: int,
    max_model_len: int,
) -> List[str]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=model,
        trust_remote_code=True,
        enable_lora=adapter is not None,
        max_lora_rank=32,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.85,
        max_num_seqs=64,
    )
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)
    lora_request = LoRARequest("adapter", 1, adapter) if adapter else None
    outputs = llm.chat(_conversations(prompts), params, lora_request=lora_request)
    return [o.outputs[0].text for o in outputs]


def generate_transformers(
    model: str,
    adapter: Optional[str],
    prompts: List[str],
    max_tokens: int,
    max_model_len: int,
) -> List[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    lm = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    if adapter:
        from peft import PeftModel

        lm = PeftModel.from_pretrained(lm, adapter)

    completions = []
    for conv in _conversations(prompts):
        input_ids = tokenizer.apply_chat_template(
            conv, add_generation_prompt=True, return_tensors="pt"
        ).to(lm.device)
        with torch.no_grad():
            out = lm.generate(
                input_ids,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        completions.append(
            tokenizer.decode(out[0, input_ids.shape[1] :], skip_special_tokens=True)
        )
    return completions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True, help="CSV with id,prompt,answer")
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B")
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter dir")
    ap.add_argument("--backend", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument("--max-tokens", type=int, default=7680)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--rel-tol", type=float, default=1e-6)
    ap.add_argument("--out", type=Path, default=Path("predictions.csv"))
    args = ap.parse_args()

    with args.data.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    prompts = [r["prompt"] for r in rows]

    backend = generate_vllm if args.backend == "vllm" else generate_transformers
    completions = backend(
        args.model, args.adapter, prompts, args.max_tokens, args.max_model_len
    )

    per_domain = defaultdict(lambda: [0, 0])
    n_correct = 0
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "prediction", "answer", "correct"])
        for row, completion in zip(rows, completions):
            pred = extract_answer(completion)
            ok = is_correct(pred, row["answer"], rel_tol=args.rel_tol)
            n_correct += ok
            domain = row.get("domain", "all")
            per_domain[domain][0] += ok
            per_domain[domain][1] += 1
            writer.writerow([row["id"], pred, row["answer"], int(ok)])

    summary = {
        "accuracy": round(n_correct / max(len(rows), 1), 4),
        "n": len(rows),
        "by_domain": {
            d: round(c / t, 4) for d, (c, t) in sorted(per_domain.items())
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
