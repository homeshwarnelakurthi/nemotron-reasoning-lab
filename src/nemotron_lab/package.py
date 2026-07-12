"""CLI: validate a LoRA adapter and package it as ``submission.zip``.

Checks that the adapter directory contains ``adapter_config.json`` plus
weights, and that the configured rank is within the serving limit, then
zips the directory contents at the archive root.

Usage:
    python -m nemotron_lab.package --adapter outputs/lora_sft/adapter
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

MAX_RANK = 32
WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def validate(adapter: Path) -> dict:
    config_path = adapter / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing {config_path}")
    if not any((adapter / w).is_file() for w in WEIGHT_FILES):
        raise FileNotFoundError(
            f"missing adapter weights ({' or '.join(WEIGHT_FILES)}) in {adapter}"
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    rank = config.get("r")
    if not isinstance(rank, int) or rank > MAX_RANK:
        raise ValueError(f"adapter rank {rank!r} exceeds the limit of {MAX_RANK}")
    return config


def package(adapter: Path, out: Path) -> None:
    config = validate(adapter)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(adapter.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(adapter))
    print(
        f"Packaged adapter (rank {config['r']}, "
        f"targets {config.get('target_modules')}) -> {out}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("submission.zip"))
    args = ap.parse_args()
    package(args.adapter, args.out)


if __name__ == "__main__":
    main()
