from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


class LLM(Protocol):
    name: str

    def complete(self, system: str | None, user: str) -> LLMResponse: ...

    def estimated_cost_usd(self, in_tok: int, out_tok: int) -> float: ...
