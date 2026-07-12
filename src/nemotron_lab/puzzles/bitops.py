"""Bit-manipulation puzzles.

A hidden transformation is applied to 8-bit unsigned integers. The model
sees several input -> output examples, must induce the rule, and apply it
to a fresh input. Each rule ships a human-readable name and a per-input
worked step so we can emit an honest gold chain-of-thought.
"""

from __future__ import annotations

import random
from typing import Callable, List, Tuple

from nemotron_lab.puzzles.base import ANSWER_INSTRUCTION, Puzzle, register

WIDTH = 8
MASK = (1 << WIDTH) - 1


def _bits(x: int) -> str:
    return format(x, f"0{WIDTH}b")


def _rotl(x: int, k: int) -> int:
    k %= WIDTH
    return ((x << k) | (x >> (WIDTH - k))) & MASK


def _reverse(x: int) -> int:
    return int(_bits(x)[::-1], 2)


def _swap_nibbles(x: int) -> int:
    return ((x & 0x0F) << 4) | (x >> 4)


def _gray(x: int) -> int:
    return x ^ (x >> 1)


Rule = Tuple[str, Callable[[int], int], Callable[[int], str]]


def _make_rules(rng: random.Random) -> List[Rule]:
    """Build the candidate rule pool with per-instance random constants."""
    c_xor = rng.randrange(1, 256)
    c_add = rng.randrange(1, 256)
    k_rot = rng.randrange(1, WIDTH)

    return [
        (
            f"XOR the input with the constant {c_xor}",
            lambda x: x ^ c_xor,
            lambda x: (
                f"{x} = {_bits(x)}; {c_xor} = {_bits(c_xor)}; "
                f"XOR gives {_bits(x ^ c_xor)} = {x ^ c_xor}"
            ),
        ),
        (
            f"add the constant {c_add} modulo 256",
            lambda x: (x + c_add) & MASK,
            lambda x: f"({x} + {c_add}) mod 256 = {(x + c_add) & MASK}",
        ),
        (
            f"rotate the 8-bit value left by {k_rot} bit(s)",
            lambda x: _rotl(x, k_rot),
            lambda x: (
                f"{x} = {_bits(x)}; rotating left by {k_rot} gives "
                f"{_bits(_rotl(x, k_rot))} = {_rotl(x, k_rot)}"
            ),
        ),
        (
            "reverse the order of the 8 bits",
            _reverse,
            lambda x: (
                f"{x} = {_bits(x)}; reversed this is "
                f"{_bits(_reverse(x))} = {_reverse(x)}"
            ),
        ),
        (
            "swap the high and low nibbles (4-bit halves)",
            _swap_nibbles,
            lambda x: (
                f"{x} = {_bits(x)}; swapping nibbles gives "
                f"{_bits(_swap_nibbles(x))} = {_swap_nibbles(x)}"
            ),
        ),
        (
            "XOR the input with itself shifted right by 1 (binary Gray code)",
            _gray,
            lambda x: (
                f"{x} = {_bits(x)}; x >> 1 = {_bits(x >> 1)}; "
                f"XOR gives {_bits(_gray(x))} = {_gray(x)}"
            ),
        ),
    ]


@register("bitops")
def generate(rng: random.Random, index: int) -> Puzzle:
    name, fn, step = rng.choice(_make_rules(rng))

    inputs = rng.sample(range(256), 5)
    examples, query = inputs[:4], inputs[4]

    example_lines = "\n".join(f"input: {x} -> output: {fn(x)}" for x in examples)
    prompt = (
        "A hidden transformation converts an 8-bit unsigned integer "
        "(range 0-255) into another 8-bit unsigned integer. Every example "
        "below follows the same fixed rule.\n\n"
        f"{example_lines}\n\n"
        "Determine the rule, then apply it to the new input.\n\n"
        f"input: {query} -> output: ?\n\n"
        f"{ANSWER_INSTRUCTION}"
    )

    check_lines = "\n".join(
        f"- {step(x)} (matches the given output {fn(x)})" for x in examples
    )
    answer = fn(query)
    reasoning = (
        "Write each example pair in binary and compare inputs with outputs:\n"
        + "\n".join(f"- {x} = {_bits(x)} -> {fn(x)} = {_bits(fn(x))}" for x in examples)
        + f"\n\nThe consistent rule is: {name}.\n\n"
        "Verify the rule against every example:\n"
        f"{check_lines}\n\n"
        f"Apply the rule to the new input {query}:\n{step(query)}."
    )

    return Puzzle(
        id=f"bitops-{index:05d}",
        domain="bitops",
        prompt=prompt,
        answer=str(answer),
        reasoning=reasoning,
    )
