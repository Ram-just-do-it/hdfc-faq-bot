"""
Tests for Phase 7 — Evaluation harness. Run: pytest tests/test_phase7.py -v
Runs the full golden set offline against the SAMPLE fixtures and checks every
PRD target is met.
"""

from pathlib import Path

import pytest

from eval.run_eval import TARGETS, offline_embed, offline_llm, run, target_met, value_present
from src.phase2_chunking.chunker import run as run_chunker
from src.phase3_embedding import embedder
from src.phase4_retrieval.retriever import Retriever

FIXTURES = Path(__file__).parent / "fixtures" / "clean"


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p7")
    (tmp / "clean").mkdir()
    for p in FIXTURES.glob("*.json"):
        (tmp / "clean" / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    run_chunker(str(tmp), samples=0)
    embedder.run(str(tmp), embed_fn=offline_embed, model_label="offline")
    r = Retriever(embed_fn=offline_embed, data_dir=str(tmp), threshold=0.5)
    return run(str(tmp), retriever=r, llm=offline_llm)


def test_golden_set_size(evaluation):
    m, results = evaluation
    assert m["cases"] == 26 and m["scored"] >= 24


@pytest.mark.parametrize("metric", list(TARGETS))
def test_prd_targets_met(evaluation, metric):
    m, results = evaluation
    fails = [(r.case["id"], [k for k, v in r.checks.items() if not v])
             for r in results if not r.skipped and not r.passed]
    assert target_met(metric, m[metric]), f"{metric}={m[metric]} failures={fails}"


def test_value_matching():
    assert value_present("The expense ratio is 0.77%.", "0.77%")
    assert value_present("Exit load: 1% if redeemed within 1 year.", "1% if redeemed within 1 year")
    assert value_present("Minimum SIP is ₹100.", "₹ 100")
    assert not value_present("The expense ratio is 0.85%.", "0.77%")
