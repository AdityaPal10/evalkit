# writing a judge

A judge is a small dataclass with three things:

1. a unique `name` (string class attribute)
2. a `description` (string)
3. a `score(example, response) -> JudgeResult` method

The contract is intentionally minimal. The runner takes care of:

- parsing your params from YAML
- iterating examples
- collecting per-example scores
- aggregating means
- gating

So your job is to turn one example + one response into a score in `[0.0, 1.0]` and a boolean.

## the LLM-as-judge pattern

Most judges in `evalkit/judges/` follow the same pattern: ask a cheap model (haiku, gpt-4o-mini)
a tightly-scoped question, parse the JSON, return a score derived from that. **The prompt design
matters more than the model choice.** A few things I had to learn:

- ask the judge for *atomic* decisions (per-claim, per-citation) and aggregate yourself
- require JSON output and parse defensively — judges occasionally wrap in code fences
- never let the judge see the reference answer if you care about reference-free metrics
- `temperature=0.0` always

## three rules of thumb

1. **Keep judges short.** If your judge file is >150 lines, you're probably doing eval logic
   the runner should be doing.
2. **Score deterministically when you can.** `citation_accuracy` doesn't need an LLM; string
   overlap and a quote check are enough for the 80% case.
3. **Always emit details.** The HTML report shows details. If a judge fails and you can't
   tell *why* from the report, fix the judge before fixing the model.

## adding your own

```python
from evalkit.judges import Judge, JudgeResult, register

@register
@dataclass
class TooManyTablesJudge:
    name: str = "too_many_tables"
    description: str = "fail if the response contains more than 3 markdown tables."
    max_tables: int = 3

    def score(self, example, response) -> JudgeResult:
        n = response.text.count("\n|")
        rough_table_count = n // 4  # heuristic; cheap
        ok = rough_table_count <= self.max_tables
        return JudgeResult(passing=ok, score=1.0 if ok else 0.0,
                           details={"tables": rough_table_count})
```

Drop it in `evalkit/judges/`, import it from `evalkit/judges/__init__.py`, and reference it
by name in any YAML.
