"""Answer extraction and grading, mirroring the competition metric.

Extraction priority:
1. content of the last ``\\boxed{...}`` (brace-aware, handles nesting),
2. a trailing "final answer is X" / "answer: X" phrase,
3. the last number anywhere in the text.

A prediction is correct if it matches the ground truth exactly as a
normalized string, or numerically within a relative tolerance.
"""

from __future__ import annotations

import math
import re
from typing import Optional

_ANSWER_PHRASE_RE = re.compile(
    r"(?:final answer(?:\s+is)?|answer(?:\s+is)?)\s*[:=]?\s*"
    r"([\-+]?\$?[\d,]*\.?\d+(?:[eE][\-+]?\d+)?)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"[\-+]?\d[\d,]*\.?\d*(?:[eE][\-+]?\d+)?")


def extract_boxed(text: str) -> Optional[str]:
    """Return the content of the last ``\\boxed{...}``, brace-aware."""
    marker = r"\boxed{"
    start = text.rfind(marker)
    if start == -1:
        return None
    i = start + len(marker)
    depth = 1
    out = []
    while i < len(text) and depth:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out) if depth == 0 else None


def extract_answer(text: str) -> Optional[str]:
    boxed = extract_boxed(text)
    if boxed is not None and boxed.strip():
        return boxed.strip()

    phrases = _ANSWER_PHRASE_RE.findall(text)
    if phrases:
        return phrases[-1]

    numbers = _NUMBER_RE.findall(text)
    if numbers:
        return numbers[-1]
    return None


def normalize(s: str) -> str:
    s = s.strip().rstrip(".").replace("$", "").replace(",", "").replace(" ", "")
    s = s.removeprefix("\\text{").removesuffix("}") if s.startswith("\\text{") else s
    return s


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def is_correct(pred: Optional[str], truth: str, rel_tol: float = 1e-6) -> bool:
    if pred is None:
        return False
    p, t = normalize(pred), normalize(truth)
    if p == t:
        return True
    pf, tf = _to_float(p), _to_float(t)
    if pf is None or tf is None:
        return False
    return math.isclose(pf, tf, rel_tol=rel_tol, abs_tol=1e-9)
