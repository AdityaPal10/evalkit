from pathlib import Path

from evalkit.config import load_config


def test_loads_grounded_rag_yaml():
    cfg = load_config(Path("evals/grounded-rag.eval.yaml"))
    assert cfg.name == "grounded-rag"
    judge_names = [j.name for j in cfg.judges]
    assert "groundedness" in judge_names
    assert "citation_accuracy" in judge_names
    # nested params decoded
    grounded = [j for j in cfg.judges if j.name == "groundedness"][0]
    assert grounded.params["passing_score"] == 0.8
