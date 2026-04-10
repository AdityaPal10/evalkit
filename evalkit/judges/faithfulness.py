from __future__ import annotations

from dataclasses import dataclass

from . import JudgeResult, register
from .groundedness import GroundednessJudge


@register
@dataclass
class FaithfulnessJudge:
    name: str = "faithfulness"
    description: str = "groundedness against the model's own quoted spans (no external context)."
    passing_score: float = 0.8

    def score(self, example, response) -> JudgeResult:
        # If the response quotes context inline, those quotes become the context.
        # If it doesn't, faithfulness is undefined — pass with score 1.
        import re

        quotes = re.findall(r'"([^"]{8,})"', response.text)
        if not quotes:
            return JudgeResult(passing=True, score=1.0, details={"skipped": "no_quotes"})

        synthetic_context = "\n".join(quotes)
        # delegate the heavy lifting
        inner = GroundednessJudge(passing_score=self.passing_score)
        # Build a faux example using the model's own quotes as the context.
        faux = type(example)(
            id=example.id,
            prompt=example.prompt,
            context=synthetic_context,
            reference_answer=example.reference_answer,
            expected_refusal=example.expected_refusal,
            meta=example.meta,
        )
        return inner.score(faux, response)
