from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console

from .config import load_config
from .report import write_html
from .runner import run_eval, write_baseline

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()


@app.command()
def run(
    config: Path,
    report: Path = typer.Option(None, help="write HTML report to this path"),
    snapshot_baseline: bool = typer.Option(
        False, help="after the run, write per-example scores as the new baseline"
    ),
):
    """Run an eval defined in a YAML config."""
    cfg = load_config(config)
    run = run_eval(cfg)

    line = f"{cfg.name}: {len(run.per_example)} examples · "
    line += " · ".join(f"{k}={v:.3f}" for k, v in run.aggregates.items())
    line += f" · ${run.total_cost_usd:.3f} · p95 {run.latency_ms_p95}ms"
    console.print(line)

    if report:
        write_html(run, report)
        console.print(f"report → {report}")

    if snapshot_baseline:
        write_baseline(run, Path("baselines") / f"{cfg.name}.json")
        console.print(f"baseline snapshot → baselines/{cfg.name}.json")

    if run.gate_failures:
        for gf in run.gate_failures:
            console.print(f"[red]gate fail: {gf}[/]")
        sys.exit(1)


@app.command(name="list-judges")
def list_judges():
    """Print the names of all registered judges."""
    from . import judges

    for n in judges.names():
        console.print(f"- {n}")


if __name__ == "__main__":
    app()
