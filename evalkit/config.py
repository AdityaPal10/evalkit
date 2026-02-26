from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


class ModelCfg(BaseModel):
    provider: str  # anthropic | openai
    name: str
    temperature: float = 0.0
    max_tokens: int = 1024


class DatasetCfg(BaseModel):
    loader: str
    path: Path | None = None
    limit: int | None = None


class JudgeCfg(BaseModel):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_yaml_item(cls, item: dict[str, Any]) -> "JudgeCfg":
        # YAML lets us write
        #   - groundedness:
        #       passing_score: 0.8
        # which parses as {"groundedness": {"passing_score": 0.8}}
        if len(item) != 1:
            raise ValueError(f"each judge entry must be a single-key mapping, got {item!r}")
        name, params = next(iter(item.items()))
        return cls(name=name, params=params or {})


class BudgetCfg(BaseModel):
    max_cost_usd: float | None = None
    max_latency_p95_ms: int | None = None


class GatesCfg(BaseModel):
    fail_below: dict[str, float] = Field(default_factory=dict)


class EvalCfg(BaseModel):
    name: str
    description: str = ""
    model: ModelCfg
    dataset: DatasetCfg
    judges: list[JudgeCfg]
    budget: BudgetCfg = Field(default_factory=BudgetCfg)
    gates: GatesCfg = Field(default_factory=GatesCfg)

    @field_validator("judges", mode="before")
    @classmethod
    def parse_judges(cls, v):
        if not isinstance(v, list):
            raise ValueError("judges must be a list")
        out = []
        for item in v:
            if isinstance(item, str):
                out.append(JudgeCfg(name=item))
            elif isinstance(item, dict):
                out.append(JudgeCfg.from_yaml_item(item))
            else:
                raise ValueError(f"bad judge entry: {item!r}")
        return out


def load_config(path: Path | str) -> EvalCfg:
    data = yaml.safe_load(Path(path).read_text())
    return EvalCfg.model_validate(data)
