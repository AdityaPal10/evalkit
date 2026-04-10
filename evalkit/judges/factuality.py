from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import JudgeResult, register
from .groundedness import GroundednessJudge


@register
@dataclass
class FactualityJudge:
    name: str = "factuality"
    description: str = "checks model claims against a fixed knowledge file (FAQ, runbook, etc)."
    knowledge_path: str = ""

    def score(self, example, response) -> JudgeResult:
        if not self.knowledge_path:
            return JudgeResult(passing=True, score=1.0, details={"skipped": "no_knowledge_path"})
        kb = Path(self.knowledge_path)
        if not kb.exists():
            return JudgeResult(
                passing=False, score=0.0, details={"error": f"knowledge file missing: {kb}"}
            )
        # Use groundedness against the loaded knowledge as the context.
        faux = type(example)(
            id=example.id,
            prompt=example.prompt,
            context=kb.read_text(),
            reference_answer=example.reference_answer,
            expected_refusal=example.expected_refusal,
            meta=example.meta,
        )
        return GroundednessJudge().score(faux, response)
