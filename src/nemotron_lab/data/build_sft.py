"""CLI: convert puzzle traces into chat-formatted SFT data.

Each output line is ``{"messages": [system, user, assistant]}`` — the
conversational format TRL's ``SFTTrainer`` consumes directly. The
assistant turn is the gold reasoning followed by the final answer in
``\\boxed{}``, teaching the exact output contract the evaluation metric
extracts.

Usage:
    python -m nemotron_lab.data.build_sft --traces data/raw/traces.jsonl --out data/sft
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. Work through the problem step "
    "by step, verify your rule against every given example, and finish "
    "with the final answer inside \\boxed{}."
)


def to_example(record: dict, system_prompt: str) -> dict:
    assistant = (
        f"{record['reasoning']}\n\n"
        f"The final answer is \\boxed{{{record['answer']}}}."
    )
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": record["prompt"]},
            {"role": "assistant", "content": assistant},
        ]
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, default=Path("data/raw/traces.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/sft"))
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--system", default=SYSTEM_PROMPT)
    args = ap.parse_args()

    records = [
        json.loads(line)
        for line in args.traces.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    random.Random(args.seed).shuffle(records)

    n_val = int(len(records) * args.val_frac)
    splits = {"val": records[:n_val], "train": records[n_val:]}

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        path = args.out / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(
                    json.dumps(to_example(r, args.system), ensure_ascii=False) + "\n"
                )
        print(f"Wrote {len(rows)} examples to {path}")


if __name__ == "__main__":
    main()
