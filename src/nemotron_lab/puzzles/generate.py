"""CLI: generate a synthetic puzzle corpus.

Writes three files to ``--out``:

- ``train.csv``   id, domain, prompt, answer          (training split)
- ``eval.csv``    id, domain, prompt, answer          (held-out split)
- ``traces.jsonl`` full records incl. gold reasoning  (training split only)

Usage:
    python -m nemotron_lab.puzzles.generate --n 3000 --seed 42 --out data/raw
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from nemotron_lab.puzzles import base


def build_corpus(n: int, seed: int) -> list:
    rng = random.Random(seed)
    doms = base.domains()
    puzzles = [base.make(doms[i % len(doms)], rng, i) for i in range(n)]
    rng.shuffle(puzzles)
    return puzzles


def _write_csv(path: Path, puzzles) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "domain", "prompt", "answer"])
        for p in puzzles:
            writer.writerow([p.id, p.domain, p.prompt, p.answer])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=3000, help="total puzzles")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-frac", type=float, default=0.1)
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    args = ap.parse_args()

    puzzles = build_corpus(args.n, args.seed)
    n_eval = int(len(puzzles) * args.eval_frac)
    eval_split, train_split = puzzles[:n_eval], puzzles[n_eval:]

    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "train.csv", train_split)
    _write_csv(args.out / "eval.csv", eval_split)

    with (args.out / "traces.jsonl").open("w", encoding="utf-8") as fh:
        for p in train_split:
            fh.write(json.dumps(p.to_record(), ensure_ascii=False) + "\n")

    print(
        f"Wrote {len(train_split)} train / {len(eval_split)} eval puzzles "
        f"across domains {base.domains()} to {args.out}"
    )


if __name__ == "__main__":
    main()
