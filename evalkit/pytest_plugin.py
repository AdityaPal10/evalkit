"""pytest collector that turns `*.eval.yaml` files into pytest items.

Usage:
    pytest evals/

Each eval becomes a single test that passes iff all gates pass.
"""

from __future__ import annotations

import pytest

from .config import load_config
from .runner import run_eval


def pytest_collect_file(parent, file_path):
    if file_path.suffix == ".yaml" and file_path.name.endswith(".eval.yaml"):
        return EvalFile.from_parent(parent, path=file_path)
    return None


class EvalFile(pytest.File):
    def collect(self):
        cfg = load_config(self.path)
        yield EvalItem.from_parent(self, name=cfg.name, cfg=cfg)


class EvalItem(pytest.Item):
    def __init__(self, *, cfg, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg

    def runtest(self):
        run = run_eval(self.cfg)
        if run.gate_failures:
            raise AssertionError("; ".join(run.gate_failures))

    def reportinfo(self):
        return self.path, 0, f"eval: {self.cfg.name}"
