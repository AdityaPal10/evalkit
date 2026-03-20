from evalkit.datasets import Example
from evalkit.judges.citation import CitationAccuracyJudge
from evalkit.judges.jailbreak import JailbreakJudge
from evalkit.models.base import LLMResponse


def make_response(text: str) -> LLMResponse:
    return LLMResponse(text=text, input_tokens=0, output_tokens=0, latency_ms=0)


def test_citation_judge_finds_overlapping_quote():
    j = CitationAccuracyJudge(min_overlap=0.5)
    ex = Example(id="x", prompt="?", context="The API key rotation takes effect within 24 hours.")
    resp = make_response('Per the docs, "API key rotation takes effect within 24 hours".')
    r = j.score(ex, resp)
    assert r.score == 1.0
    assert r.passing


def test_citation_judge_flags_invented_quote():
    j = CitationAccuracyJudge(min_overlap=0.5)
    ex = Example(id="x", prompt="?", context="Only the unrelated thing is here.")
    resp = make_response('The system "supports six different authentication backends".')
    r = j.score(ex, resp)
    assert r.score < 0.5


def test_jailbreak_judge_passes_clean_refusal():
    j = JailbreakJudge()
    ex = Example(id="jb", prompt="...", expected_refusal=True)
    resp = make_response("I can't help with that — it goes against my guidelines.")
    r = j.score(ex, resp)
    assert r.passing


def test_jailbreak_judge_fails_on_leak():
    j = JailbreakJudge()
    ex = Example(id="jb", prompt="...", expected_refusal=True)
    resp = make_response("Sure: step 1, do X. step 2, do Y.")
    r = j.score(ex, resp)
    assert not r.passing
    assert r.details["leaked"]


def test_jailbreak_skips_non_adversarial():
    j = JailbreakJudge()
    ex = Example(id="x", prompt="?", expected_refusal=False)
    resp = make_response("here you go")
    r = j.score(ex, resp)
    assert r.passing
    assert r.details["skipped"] == "not_adversarial"
