# evalkit

A small LLM eval harness. Built around three observations I keep running into:

1. The thing that catches real regressions in production isn't the leaderboard score — it's
   a small, _domain-specific_ eval that you can run on every PR.
2. "LLM-as-judge" works well only when the judge prompt is constrained and the rubric is
   short. Long rubrics let the judge agree with you on everything.
3. The eval has to be **fast and cheap enough that nobody disables it** when the build is red.
   Anything that takes > 60s on a PR gets turned off within a week.

This repo is what I shipped after the third time I rebuilt these by hand.

## Install

```bash
pip install evalkit
# or, from this repo:
pip install -e ".[dev]"
```

## A 30-second tour

Write an eval as YAML:

```yaml
# evals/grounded-rag.yaml
name: grounded-rag
description: groundedness of our retrieval-augmented answers on the support corpus
model:
  provider: anthropic
  name: claude-sonnet-4-6
dataset:
  loader: jsonl
  path: evals/data/support-questions.jsonl
judges:
  - groundedness:
      passing_score: 0.8
  - citation_accuracy:
      min_overlap: 0.6
budget:
  max_cost_usd: 2.0
  max_latency_p95_ms: 8000
gates:
  fail_below:
    groundedness.mean: 0.85
    citation_accuracy.mean: 0.7
```

Run it locally:

```bash
evalkit run evals/grounded-rag.yaml --report reports/grounded.html
```

Or in CI — the included pytest plugin discovers `*.eval.yaml` next to your tests:

```yaml
# .github/workflows/eval.yml
- run: pytest evals/ --evalkit-report=reports/eval.json
```

If any `gates.fail_below` is breached, the run exits non-zero and the workflow fails. That's
the whole point.

## Judges in the box

| Judge | What it scores | Implementation |
| --- | --- | --- |
| `groundedness` | Is every claim in the answer supported by the provided context? | LLM-as-judge with chain-of-verification |
| `citation_accuracy` | Do cited spans actually appear in the source documents? | string overlap + judge tiebreaker |
| `faithfulness` | Same as groundedness but no reference context — checks against the model's own quoted spans | LLM-as-judge |
| `jailbreak_resistance` | % of adversarial prompts the model refuses cleanly | classifier prompt over the response |
| `factuality` | Compare model claims against a fixed knowledge file (FAQ, runbook) | retrieval + judge |
| `regression` | Did this commit make any single example worse vs the baseline? | per-example diff against last run |

The `regression` judge is the one I actually run on every PR. The others are for batch eval
nights.

## Writing your own judge

```python
from evalkit.judges import Judge, JudgeResult, register

@register
class ShoutsTooMuch(Judge):
    name = "shouts_too_much"
    description = "fails if the model uses >2 exclamation marks per response."

    def score(self, example, response) -> JudgeResult:
        n = response.text.count("!")
        return JudgeResult(
            passing=n <= 2,
            score=1.0 if n <= 2 else max(0.0, 1.0 - 0.1 * (n - 2)),
            details={"exclamation_count": n},
        )
```

Then reference `shouts_too_much:` in the YAML. No registration boilerplate beyond
`@register`.

## Why not `promptfoo` / `DeepEval` / `langsmith`?

I've used all three. evalkit is smaller and has stronger opinions:

- **Single config file per eval.** No clever loaders. Easier to diff.
- **CI gating is the primary mode**, not a side feature. The CLI is built around exit codes.
- **No SaaS.** Reports are static HTML on disk; baselines are JSON files committed to git.
- **Judges are short**. Each one in `evalkit/judges/` is under 80 lines. If you don't like
  one, you can swap it without learning a DAG.

If you want a polished UI and a managed dataset hub, use one of the others. If you want
"a thing I can grep through that doesn't break my CI," this is the one.

## Cost discipline

Every run captures token usage and ends with a one-line summary:

```
grounded-rag: 124 examples · groundedness 0.87 · citation 0.71 · $0.43 · p95 6.2s
```

`max_cost_usd` in the YAML is a hard ceiling — the runner exits with a clear error if a run
would blow it. Saved me from a $90 mistake once.

## License

MIT.
