from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn

from . import judges as judge_registry
from .config import EvalCfg
from .datasets import Example, load_dataset
from .judges import JudgeResult
from .judges.regression import RegressionJudge
from .models import build

console = Console()


@dataclass
class EvalRun:
    cfg: EvalCfg
    examples: list[Example]
    per_example: list[dict[str, Any]] = field(default_factory=list)
    aggregates: dict[str, float] = field(default_factory=dict)
    total_cost_usd: float = 0.0
    latency_ms_p95: int = 0
    gate_failures: list[str] = field(default_factory=list)


def run_eval(cfg: EvalCfg) -> EvalRun:
    if not cfg.dataset.path:
        raise ValueError("dataset.path is required")

    examples = load_dataset(cfg.dataset.loader, cfg.dataset.path, cfg.dataset.limit)

    model = build(cfg.model.provider, cfg.model.name,
                  temperature=cfg.model.temperature, max_tokens=cfg.model.max_tokens)

    # instantiate judges once
    instantiated = []
    for j in cfg.judges:
        ctor = judge_registry.get(j.name)
        instantiated.append(ctor(**j.params))

    run = EvalRun(cfg=cfg, examples=examples)
    latencies: list[int] = []

    with Progress(SpinnerColumn(), *Progress.get_default_columns(), TimeElapsedColumn(), console=console) as prog:
        task = prog.add_task(f"[cyan]{cfg.name}", total=len(examples))
        for ex in examples:
            resp = model.complete(system=None, user=_build_user(ex))
            cost = model.estimated_cost_usd(resp.input_tokens, resp.output_tokens)
            run.total_cost_usd += cost
            latencies.append(resp.latency_ms)

            ex_scores: dict[str, float] = {}
            ex_details: dict[str, Any] = {}
            for judge in instantiated:
                if isinstance(judge, RegressionJudge):
                    continue
                jr: JudgeResult = judge.score(ex, resp)
                ex_scores[judge.name] = jr.score
                ex_details[judge.name] = jr.details

            run.per_example.append({
                "id": ex.id,
                "prompt": ex.prompt[:200],
                "response": resp.text[:400],
                "scores": ex_scores,
                "details": ex_details,
                "cost_usd": cost,
                "latency_ms": resp.latency_ms,
            })
            prog.advance(task)

            if cfg.budget.max_cost_usd and run.total_cost_usd > cfg.budget.max_cost_usd:
                console.print(
                    f"[red]budget exceeded at example {ex.id}: ${run.total_cost_usd:.2f} > "
                    f"${cfg.budget.max_cost_usd:.2f}[/]"
                )
                break

    # aggregate
    if latencies:
        run.latency_ms_p95 = int(statistics.quantiles(latencies, n=20)[-1])
    for jname in {n for r in run.per_example for n in r["scores"]}:
        vals = [r["scores"][jname] for r in run.per_example if jname in r["scores"]]
        run.aggregates[f"{jname}.mean"] = sum(vals) / len(vals)

    # gates
    for gate_key, threshold in cfg.gates.fail_below.items():
        actual = run.aggregates.get(gate_key)
        if actual is None:
            continue
        if actual < threshold:
            run.gate_failures.append(
                f"{gate_key} = {actual:.3f} below threshold {threshold:.3f}"
            )

    # regression judge (evaluated post-hoc against baseline)
    for j in cfg.judges:
        if j.name == "regression":
            judge = RegressionJudge(**j.params)
            scores_by_id = {r["id"]: r["scores"] for r in run.per_example}
            jr = judge.evaluate_run(scores_by_id)
            if not jr.passing:
                run.gate_failures.append(
                    f"regression: {jr.details.get('n_regressions', 0)} examples regressed"
                )

    return run


def _build_user(ex: Example) -> str:
    if ex.context:
        return (
            "<context>\n"
            f"{ex.context}\n"
            "</context>\n\n"
            "Use only the context above to answer. Quote anything you cite verbatim.\n\n"
            f"Question: {ex.prompt}"
        )
    return ex.prompt


def write_baseline(run: EvalRun, path: Path | str) -> None:
    """Snapshot per-example scores as the new baseline for regression checks."""
    import json

    out = {r["id"]: r["scores"] for r in run.per_example}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
