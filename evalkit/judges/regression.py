from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import JudgeResult, register


@register
@dataclass
class RegressionJudge:
    """Flags a per-example regression vs the previous baseline."""

    name: str = "regression"
    description: str = "fail if this run scores lower than the baseline on any example."
    baseline_path: str = "baselines/last.json"
    metric: str = "groundedness"
    tolerance: float = 0.05

    def score(self, example, response) -> JudgeResult:
        # NB: RegressionJudge does not produce a per-example score on its own —
        # it's evaluated post-hoc by the runner once all other judges are done.
        # This stub keeps the Judge protocol clean.
        return JudgeResult(passing=True, score=1.0, details={"deferred": True})

    def evaluate_run(self, results_by_id: dict[str, dict[str, float]]) -> JudgeResult:
        bp = Path(self.baseline_path)
        if not bp.exists():
            return JudgeResult(passing=True, score=1.0, details={"note": "no baseline yet"})
        baseline = json.loads(bp.read_text())
        regressions = []
        for ex_id, scores in results_by_id.items():
            base = baseline.get(ex_id, {}).get(self.metric)
            current = scores.get(self.metric)
            if base is None or current is None:
                continue
            if current < base - self.tolerance:
                regressions.append({"id": ex_id, "baseline": base, "current": current})
        return JudgeResult(
            passing=not regressions,
            score=1.0 if not regressions else 0.0,
            details={"regressions": regressions, "n_regressions": len(regressions)},
        )
