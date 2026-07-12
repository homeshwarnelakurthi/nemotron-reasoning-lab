"""Synthetic reasoning puzzle generators.

Each domain module registers a generator with the shared registry in
``base``. Importing this package pulls in every domain so that
``base.domains()`` reflects the full catalogue.
"""

from nemotron_lab.puzzles import algebra, bitops, sequences  # noqa: F401
from nemotron_lab.puzzles.base import Puzzle, domains, make  # noqa: F401
