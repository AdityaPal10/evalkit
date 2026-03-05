from __future__ import annotations

import os
import time
from dataclasses import dataclass

from anthropic import Anthropic
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .base import LLMResponse


# Prices in USD per 1M tokens. Update when Anthropic does.
# These are the public ones at time of writing — the runner will warn if a
# model name isn't in this table.
_PRICES = {
    "claude-opus-4-7":   {"in": 15.00, "out": 75.00},
    "claude-sonnet-4-6": {"in":  3.00, "out": 15.00},
    "claude-haiku-4-5":  {"in":  0.80, "out":  4.00},
}


@dataclass
class AnthropicClient:
    model: str
    temperature: float = 0.0
    max_tokens: int = 1024

    def __post_init__(self):
        self._cli = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    @property
    def name(self) -> str:
        return self.model

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def complete(self, system: str | None, user: str) -> LLMResponse:
        t0 = time.monotonic()
        msg = self._cli.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system or "",
            messages=[{"role": "user", "content": user}],
        )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return LLMResponse(
            text=text,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            latency_ms=elapsed_ms,
        )

    def estimated_cost_usd(self, in_tok: int, out_tok: int) -> float:
        p = _PRICES.get(self.model)
        if not p:
            return 0.0
        return (in_tok / 1_000_000) * p["in"] + (out_tok / 1_000_000) * p["out"]
