"""evalkit — small LLM eval harness."""

__version__ = "0.6.2"

from .runner import EvalRun, run_eval
from .judges import register, Judge, JudgeResult

__all__ = ["EvalRun", "run_eval", "register", "Judge", "JudgeResult"]
