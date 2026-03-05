from __future__ import annotations

import os
import time
from dataclasses import dataclass

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from .base import LLMResponse


_PRICES = {
    "gpt-4o-mini": {"in": 0.15, "out": 0.60},
    "gpt-4o":      {"in": 2.50, "out": 10.00},
    "gpt-4.1":     {"in": 2.00, "out":  8.00},
}


@dataclass
class OpenAIClient:
    model: str
    temperature: float = 0.0
    max_tokens: int = 1024

    def __post_init__(self):
        self._cli = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    @property
    def name(self) -> str:
        return self.model

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=1, max=20), reraise=True)
    def complete(self, system: str | None, user: str) -> LLMResponse:
        t0 = time.monotonic()
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        resp = self._cli.chat.completions.create(
            model=self.model,
            messages=msgs,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        ms = int((time.monotonic() - t0) * 1000)
        choice = resp.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
            latency_ms=ms,
        )

    def estimated_cost_usd(self, in_tok: int, out_tok: int) -> float:
        p = _PRICES.get(self.model)
        if not p:
            return 0.0
        return (in_tok / 1_000_000) * p["in"] + (out_tok / 1_000_000) * p["out"]
