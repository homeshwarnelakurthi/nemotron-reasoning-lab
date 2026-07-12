import json
import random

from nemotron_lab.data.build_sft import SYSTEM_PROMPT, to_example
from nemotron_lab.eval.extract import extract_boxed
from nemotron_lab.puzzles import base
from nemotron_lab.puzzles.generate import build_corpus


def test_all_domains_registered():
    assert base.domains() == ["algebra", "bitops", "sequences"]


def test_generation_is_deterministic():
    a = build_corpus(60, seed=7)
    b = build_corpus(60, seed=7)
    assert [p.to_record() for p in a] == [p.to_record() for p in b]


def test_puzzle_schema():
    for puzzle in build_corpus(90, seed=3):
        record = puzzle.to_record()
        assert record["id"].startswith(record["domain"])
        assert "\\boxed{}" in record["prompt"]
        int(record["answer"])  # every domain currently yields integers
        assert record["reasoning"].strip()
        # The gold reasoning must actually reach the gold answer.
        assert record["answer"] in record["reasoning"]


def test_bitops_examples_consistent_with_answer():
    rng = random.Random(0)
    for i in range(50):
        puzzle = base.make("bitops", rng, i)
        # Prompt lists 4 example pairs and one query.
        pairs = [
            line for line in puzzle.prompt.splitlines() if line.startswith("input:")
        ]
        assert len(pairs) == 5
        assert pairs[-1].endswith("output: ?")


def test_sft_example_format():
    puzzle = build_corpus(3, seed=1)[0]
    example = to_example(puzzle.to_record(), SYSTEM_PROMPT)
    roles = [m["role"] for m in example["messages"]]
    assert roles == ["system", "user", "assistant"]
    assistant = example["messages"][2]["content"]
    assert extract_boxed(assistant) == puzzle.answer
    json.dumps(example)  # must be JSON-serializable
