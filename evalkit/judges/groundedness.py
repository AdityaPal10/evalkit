from __future__ import annotations

import json
import re
from dataclasses import dataclass

from . import JudgeResult, register
from ..models import build


_PROMPT = """You are a strict grader. The model was asked a question with the following context.

<context>
{context}
</context>

The model's answer was:
<answer>
{answer}
</answer>

Break the answer into atomic factual claims. For each, decide whether the claim is
DIRECTLY supported by the context (Y), partially supported (P), or unsupported (N).

Reply with JSON only, no prose:
{{"claims": [{{"text": "...", "support": "Y|P|N"}}, ...]}}
"""


@register
@dataclass
class GroundednessJudge:
    name: str = "groundedness"
    description: str = "fraction of atomic claims supported by the provided context."
    passing_score: float = 0.8
    judge_model: str = "claude-haiku-4-5"
    judge_provider: str = "anthropic"

    def score(self, example, response) -> JudgeResult:
        if not example.context:
            # No context to ground against — skip rather than score 0.
            return JudgeResult(passing=True, score=1.0, details={"skipped": "no_context"})

        judge = build(self.judge_provider, self.judge_model, temperature=0.0)
        prompt = _PROMPT.format(context=example.context, answer=response.text)
        resp = judge.complete(system=None, user=prompt)
        claims = _parse_claims(resp.text)
        if not claims:
            return JudgeResult(
                passing=False,
                score=0.0,
                details={"error": "judge returned no claims", "raw": resp.text[:500]},
            )
        # Weight: Y=1.0, P=0.5, N=0.0
        total = sum({"Y": 1.0, "P": 0.5, "N": 0.0}[c["support"]] for c in claims)
        score = total / len(claims)
        return JudgeResult(
            passing=score >= self.passing_score,
            score=score,
            details={
                "claims": claims,
                "n_claims": len(claims),
                "judge_tokens": resp.input_tokens + resp.output_tokens,
            },
        )


def _parse_claims(text: str) -> list[dict]:
    # judges occasionally wrap JSON in fences. tolerate.
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
        return [c for c in obj.get("claims", []) if c.get("support") in ("Y", "P", "N")]
    except json.JSONDecodeError:
        return []
