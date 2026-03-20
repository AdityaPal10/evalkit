from __future__ import annotations

import re
from dataclasses import dataclass

from . import JudgeResult, register


# Captures quoted strings, [bracket-style] citations, or "as the doc says: ..." spans.
# Keep it loose; precision goes up after the overlap check.
_QUOTE_RE = re.compile(r'"([^"]{8,})"|\[([^\]\n]{8,})\]')


@register
@dataclass
class CitationAccuracyJudge:
    name: str = "citation_accuracy"
    description: str = "fraction of cited spans that appear (fuzzy-match) in the source context."
    min_overlap: float = 0.6   # token-overlap threshold for a cite to count as 'present'

    def score(self, example, response) -> JudgeResult:
        if not example.context:
            return JudgeResult(passing=True, score=1.0, details={"skipped": "no_context"})

        cites = [g[0] or g[1] for g in _QUOTE_RE.findall(response.text)]
        cites = [c.strip() for c in cites if c.strip()]
        if not cites:
            # No cites at all is its own failure mode — but a soft one.
            return JudgeResult(
                passing=False,
                score=0.0,
                details={"n_cites": 0, "note": "no quoted/bracketed citations found"},
            )

        ctx_tokens = set(_tokens(example.context))
        per_cite = []
        for c in cites:
            tks = _tokens(c)
            if not tks:
                per_cite.append(0.0)
                continue
            overlap = sum(1 for t in tks if t in ctx_tokens) / len(tks)
            per_cite.append(overlap)
        passed = [o >= self.min_overlap for o in per_cite]
        score = sum(passed) / len(passed)
        return JudgeResult(
            passing=score >= 0.7,
            score=score,
            details={"cites": cites, "overlap": per_cite},
        )


_WORD = re.compile(r"\w+")


def _tokens(s: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(s)]
