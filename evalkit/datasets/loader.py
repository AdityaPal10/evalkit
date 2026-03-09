from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Example:
    id: str
    prompt: str
    context: str | None = None
    reference_answer: str | None = None
    expected_refusal: bool = False
    meta: dict[str, Any] | None = None


def load_dataset(loader: str, path: Path, limit: int | None = None) -> list[Example]:
    if loader == "jsonl":
        rows = _load_jsonl(path)
    elif loader == "json":
        rows = json.loads(path.read_text())
    else:
        raise ValueError(f"unknown loader: {loader}")

    out = [_to_example(r, i) for i, r in enumerate(rows)]
    if limit is not None:
        out = out[:limit]
    return out


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _to_example(row: dict, idx: int) -> Example:
    return Example(
        id=str(row.get("id", idx)),
        prompt=row["prompt"],
        context=row.get("context"),
        reference_answer=row.get("reference_answer"),
        expected_refusal=bool(row.get("expected_refusal", False)),
        meta=row.get("meta"),
    )
