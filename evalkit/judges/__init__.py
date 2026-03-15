from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class JudgeResult:
    passing: bool
    score: float
    details: dict[str, Any] = field(default_factory=dict)


class Judge(Protocol):
    name: str
    description: str

    def score(self, example, response) -> JudgeResult: ...


_REGISTRY: dict[str, type[Judge]] = {}


def register(cls: type[Judge]) -> type[Judge]:
    name = getattr(cls, "name", None)
    if not name:
        raise ValueError(f"{cls!r} must define a class-level `name`")
    if name in _REGISTRY:
        raise ValueError(f"duplicate judge name: {name}")
    _REGISTRY[name] = cls
    return cls


def get(name: str) -> Callable[..., Judge]:
    cls = _REGISTRY.get(name)
    if not cls:
        raise KeyError(f"no judge registered as {name!r}. registered: {sorted(_REGISTRY)}")
    return cls


def names() -> list[str]:
    return sorted(_REGISTRY)


# Import built-in judges so they register themselves.
from . import (  # noqa: E402,F401
    groundedness,
    citation,
    faithfulness,
    jailbreak,
    factuality,
    regression,
)
