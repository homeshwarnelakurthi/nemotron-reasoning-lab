"""Algebraic rule-induction puzzles.

A hidden polynomial with integer coefficients maps x to y. The model sees
several evaluations and must compute the polynomial at a new point. Linear
instances use arbitrary sample points; quadratic instances use consecutive
points so the gold reasoning can run clean finite differences.
"""

from __future__ import annotations

import random

from nemotron_lab.puzzles.base import ANSWER_INSTRUCTION, Puzzle, register


def _linear(rng: random.Random, index: int) -> Puzzle:
    a = rng.choice([v for v in range(-9, 10) if v not in (0, 1)])
    b = rng.randint(-20, 20)
    f = lambda x: a * x + b  # noqa: E731

    xs = sorted(rng.sample(range(1, 15), 3))
    q = rng.randint(16, 40)

    lines = "\n".join(f"f({x}) = {f(x)}" for x in xs)
    prompt = (
        "A machine applies a fixed rule y = f(x), where f is a polynomial "
        "with integer coefficients.\n\n"
        f"{lines}\n\n"
        f"Find f({q}).\n\n{ANSWER_INSTRUCTION}"
    )

    x0, x1, x2 = xs
    slope = (f(x1) - f(x0)) // (x1 - x0)
    reasoning = (
        "Test whether f is linear, f(x) = a*x + b.\n"
        f"Slope between the first two points: ({f(x1)} - {f(x0)}) / ({x1} - {x0}) "
        f"= {f(x1) - f(x0)} / {x1 - x0} = {slope}, so a = {slope}.\n"
        f"Then b = f({x0}) - a*{x0} = {f(x0)} - {slope * x0} = {b}.\n"
        f"Check the third point: f({x2}) = {slope}*{x2} + {b} = {f(x2)}, "
        "which matches, so f(x) = "
        f"{a}*x + {b} is confirmed.\n"
        f"Therefore f({q}) = {a}*{q} + {b} = {a * q} + {b} = {f(q)}."
    )

    return Puzzle(
        id=f"algebra-{index:05d}",
        domain="algebra",
        prompt=prompt,
        answer=str(f(q)),
        reasoning=reasoning,
    )


def _quadratic(rng: random.Random, index: int) -> Puzzle:
    a = rng.choice([v for v in range(-5, 6) if v != 0])
    b = rng.randint(-9, 9)
    c = rng.randint(-15, 15)
    f = lambda x: a * x * x + b * x + c  # noqa: E731

    xs = [1, 2, 3, 4]
    q = rng.randint(6, 12)

    lines = "\n".join(f"f({x}) = {f(x)}" for x in xs)
    prompt = (
        "A machine applies a fixed rule y = f(x), where f is a polynomial "
        "with integer coefficients.\n\n"
        f"{lines}\n\n"
        f"Find f({q}).\n\n{ANSWER_INSTRUCTION}"
    )

    ys = [f(x) for x in xs]
    d1 = [ys[i + 1] - ys[i] for i in range(3)]
    d2 = [d1[i + 1] - d1[i] for i in range(2)]
    reasoning = (
        "Use finite differences on the consecutive inputs 1..4.\n"
        f"Values: {ys}.\n"
        f"First differences: {d1}.\n"
        f"Second differences: {d2} - constant, so f is quadratic, "
        "f(x) = a*x^2 + b*x + c.\n"
        f"The constant second difference equals 2a, so a = {d2[0]} / 2 = {a}.\n"
        f"From f(1) and f(2): f(2) - f(1) = 3a + b = {d1[0]}, "
        f"so b = {d1[0]} - {3 * a} = {b}.\n"
        f"From f(1) = a + b + c = {ys[0]}: c = {ys[0]} - {a} - {b} = {c}.\n"
        f"Check f(4) = {a}*16 + {b}*4 + {c} = {f(4)}, which matches.\n"
        f"Therefore f({q}) = {a}*{q * q} + {b}*{q} + {c} = {f(q)}."
    )

    return Puzzle(
        id=f"algebra-{index:05d}",
        domain="algebra",
        prompt=prompt,
        answer=str(f(q)),
        reasoning=reasoning,
    )


@register("algebra")
def generate(rng: random.Random, index: int) -> Puzzle:
    if rng.random() < 0.5:
        return _linear(rng, index)
    return _quadratic(rng, index)
