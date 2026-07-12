"""Core abstractions shared by every puzzle domain."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List


@dataclass
class Puzzle:
    """A single reasoning puzzle with a gold chain-of-thought.

    Attributes:
        id: Stable unique identifier, e.g. ``bitops-00042``.
        domain: Generator domain name.
        prompt: Full problem statement shown to the model.
        answer: Ground-truth final answer as a plain string.
        reasoning: Gold step-by-step derivation used as the SFT target.
    """

    id: str
    domain: str
    prompt: str
    answer: str
    reasoning: str

    def to_record(self) -> dict:
        return asdict(self)


GeneratorFn = Callable[[random.Random, int], Puzzle]

_REGISTRY: Dict[str, GeneratorFn] = {}


def register(domain: str) -> Callable[[GeneratorFn], GeneratorFn]:
    """Class decorator registering a puzzle generator under ``domain``."""

    def deco(fn: GeneratorFn) -> GeneratorFn:
        if domain in _REGISTRY:
            raise ValueError(f"domain already registered: {domain}")
        _REGISTRY[domain] = fn
        return fn

    return deco


def domains() -> List[str]:
    return sorted(_REGISTRY)


def make(domain: str, rng: random.Random, index: int) -> Puzzle:
    """Generate the ``index``-th puzzle of ``domain`` using ``rng``."""
    return _REGISTRY[domain](rng, index)


ANSWER_INSTRUCTION = (
    "Provide the final numeric answer inside \\boxed{}."
)
